import torch
import torch.nn.functional as F
from typing import List, Union, Tuple, cast, Callable
from torch import Tensor, mean, sqrt, sum, zeros
from einops import repeat  # type: ignore
from pytorch3d.ops import knn_points  # type: ignore


def batchify(inputs: List[Tensor], required_dim: int) -> Tuple[bool, List[Tensor]]:
    """Batchify input tensors if needed.

    All the input tensors with a number of dimensions smaller than
    required_dim will be expanded with a leading batch dimension.

    Args:
        inputs: The tensors to batchify.
        required_dim: The required number of dimensions.

    Returns:
        - A flag that indicates wether one of the inputs has been batchified.
        - The batchified tensors.
    """
    results: List[Tensor] = []
    has_changed = False

    for t in inputs:
        has_changed = len(t.shape) < required_dim or has_changed
        batched_t = torch.unsqueeze(t, dim=0) if has_changed else t
        results.append(batched_t)

    return has_changed, results



def unbatchify(inputs: List[Tensor]) -> List[Tensor]:
    """Remove batch dimension from input tensors.

    Args:
        inputs: The tensors to unbatchify.

    Returns:
        The unbatchified tensors.
    """
    results: List[Tensor] = []
    for t in inputs:
        unbatched_t = torch.squeeze(t, dim=0)
        results.append(unbatched_t)

    return results

def compute_udf_from_pcd(
    pcd: Tensor,
    num_queries_on_surface: int = 10_000,
    queries_stds: List[float] = [0.003, 0.01, 0.1],
    num_queries_per_std: List[int] = [5_000, 4_000, 500, 500],
    coords_range: Tuple[float, float] = (-1, 1),
    max_dist: float = 0.1,
    convert_to_bce_labels: bool = False,
    use_cuda: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Compute the unsigned distance function for a given pcd.

    Query points are sampled in 3 ways:
    - by sampling points directly from the surface (i.e., the input cloud).
    - by adding gaussian noise to the cloud, according to the given standard deviations.
    - by sampling points uniformly in the given range.
    Distances are clipped to max_dist.

    Args:
        pcd: The tensor with the point cloud with shape (N, 3).
        num_queries_on_surface: Number of points to sample from the input cloud.
            Defaults to 10_000.
        queries_stds: A list of standard deviations to compute the gaussian noise
            to obtain query points. Defaults to [0.003, 0.01, 0.1].
        num_queries_per_std: A list with the number of query points to compute for each
            standard deviation. The last number refers to query points sampled
            uniformly in the given range (i.e., len(num_queries_per_std) = len(queries_stds) + 1).
            Defaults to [5_000, 4_000, 500, 500].
        coords_range: The range for the queries coordinates. Defaults to (-1, 1).
        max_dist: The clip value for computed distances. Defaults to 0.1.
        convert_to_bce_labels: If True, convert distances to labels
            in the [0, 1] range, with 0=max_dist and 1=surface. Defaults to False.
        use_cuda: If True, use CUDA to speed up KNN. Defaults to True.

    Returns:
        - The tensor with the query coordinates with shape (N, 3).
        - The tensor with the computed sdf or occupancy with shape (N,).
    """
    device = "cuda" if use_cuda else "cpu"

    queries_on_surface = random_point_sampling(pcd.to(device), num_queries_on_surface).cpu()
    distances_on_surface = torch.zeros(num_queries_on_surface)

    queries = sample_points_around_pcd(pcd, queries_stds, num_queries_per_std, coords_range, device)
    _, _, distances = knn(queries, pcd.to(device), 1)
    queries = queries.cpu()
    distances = distances.cpu().squeeze(-1)

    queries = torch.cat([queries_on_surface, queries], dim=0)
    distances = torch.cat([distances_on_surface, distances], dim=0)

    values = torch.clip(distances, min=0, max=max_dist)

    if convert_to_bce_labels:
        values /= max_dist
        values = 1 - values

    return queries, values


def random_point_sampling(pcd: Tensor, num_points: int) -> Tensor:
    """Sample the requested number of points from the given point cloud(s).

    Points are sampled randomly. If num_points is greater than NUM_POINTS,
    then points are sampled with replacement.

    Args:
        pcd: The input point cloud(s) with shape ([B,] NUM_POINTS, D).
        num_points: The number of points to sample.

    Returns:
        The sampled points with shape ([B,] NUM_SAMPLED_POINTS, D).
    """
    batched, [pcd] = batchify([pcd], 3)

    batch_size, original_num_points, _ = pcd.shape

    weights = torch.ones((batch_size, original_num_points), dtype=torch.float)
    weights = weights.to(pcd.device)

    replacement = original_num_points < num_points
    indices_to_sample = torch.multinomial(weights, num_points, replacement=replacement)

    batch_indices = torch.arange(batch_size).reshape(batch_size, 1)
    sampled_points = pcd[batch_indices, indices_to_sample]

    if batched:
        [sampled_points] = unbatchify([sampled_points])

    return sampled_points



def sample_pcds_from_udfs(
    udfs_func: Callable[[Tensor, List[int]], Tensor],
    num_pcds: int,
    num_samples_forward: int,
    coords_range: Tuple[float, float],
    th_pred: float,
    th_surf: float,
    num_out_points: int,
    num_steps_refinement: int,
) -> Tensor:
    """Sample point clouds from UDFs.

    The function samples num_pcds point clouds in parallel, querying udfs_func with
    batch of coordinates. Thus, udfs_func must support batch forwards.
    udfs_func is provided also with the list of indices of items that are currently computed:
    e.g., if this function is used to sample a batch of 4 point clouds, initially udfs_func
    will be called with indices [0, 1, 2, 3]. If after some iteration, no further sampling is
    needed for clouds 1 and 3, udfs_func will be called with indices [0, 2].
    Each query is moved to the surface of its cloud according to the predicted UDF
    and to the gradient of the computed UDF. Additionally, this procedure is repeated
    iteratively to refine results, since predictions are supposed to be more accurate
    close to the surface.

    Args:
        udfs_func: A function that will be queried with a batch of coordinates and with
            a list of indices indicating to which item is associated each element of the
            batch. The function must return the predicted UDF for each coordinate.
        num_samples_forward: The number of coordinates for each item of the batch when
            querying udfs_func.
        coords_range: The range for the queries coordinates.
        th_pred: The threshold used to keep/discard queries after the first coarse prediction.
            Only queries with predicted UDF <= th_pred are kept.
        th_surf: The threshold used to keep/discard points after refinement. Only points
            with refined UDF <= th_surf are kept.
        num_out_points: The number of points for the sampled clouds.
        num_steps_refinement: The number of refinement steps (at least 1).

    Returns:
        A single tensor with the batch of sampled point clouds.
    """
    assert num_steps_refinement >= 1

    batch_size = num_pcds

    pcds = [torch.empty((0, 3)).cuda() for _ in range(batch_size)]
    remaining = list(range(batch_size))
    while remaining:
        batch_indices = torch.tensor(remaining).cuda()
        batch_indices = repeat(batch_indices, "n -> n r", r=num_samples_forward)
        
        samples = torch.rand(len(remaining), num_samples_forward, 3).cuda()
        samples *= coords_range[1] - coords_range[0]
        samples += coords_range[0]
        
        for refinement_step in range(num_steps_refinement):
            samples = samples.reshape(len(remaining), -1, 3)
            batch_indices = batch_indices.reshape(len(remaining), -1)

            samples = samples.detach().clone()
            samples.requires_grad = True

            preds = udfs_func(samples, remaining)
            preds.sum().backward()  # type: ignore

            grads = cast(Tensor, samples.grad)
            directions = F.normalize(grads, dim=-1)

            batch_indices = batch_indices.reshape(-1)
            samples = samples.reshape(-1, 3)
            preds = preds.reshape(-1)
            directions = directions.reshape(-1, 3)

            if refinement_step == 0:
                mask = preds <= th_pred
                samples = samples[mask]
                batch_indices = batch_indices[mask]
                preds = preds[mask]
                directions = directions[mask]

                min_taken = min([torch.count_nonzero(batch_indices == i).item() for i in remaining])
                min_taken = cast(int, min_taken)
                new_batch_indices = []
                new_samples = []
                new_preds = []
                new_directions = []

                for i in remaining:
                    mask = batch_indices == i
                    new_batch_indices.append(batch_indices[mask][:min_taken])
                    new_samples.append(samples[mask][:min_taken])
                    new_preds.append(preds[mask][:min_taken])
                    new_directions.append(directions[mask][:min_taken])

                batch_indices = torch.stack(new_batch_indices, dim=0)
                samples = torch.stack(new_samples, dim=0)
                preds = torch.stack(new_preds, dim=0)
                directions = torch.stack(new_directions, dim=0)

            samples = samples - directions * preds.unsqueeze(-1)

        mask = preds <= th_surf
        samples = samples[mask]
        batch_indices = batch_indices[mask]

        for i in remaining:
            available_points = samples[batch_indices == i]
            needed_points = num_out_points - pcds[i].shape[0]
            if available_points.shape[0] > needed_points:
                available_points = random_point_sampling(available_points, needed_points)
            pcds[i] = torch.cat([pcds[i], available_points], dim=0)

        remaining = [i for i in range(batch_size) if pcds[i].shape[0] < num_out_points]

    return torch.stack(pcds, dim=0)


def sample_points_around_pcd(
    pcd: Tensor,
    stds: List[float],
    num_points_per_std: List[int],
    coords_range: Tuple[float, float],
    device: str = "cpu",
) -> Tensor:
    """Sample points around the given point cloud.

    Points are sampled by adding gaussian noise to the input cloud,
    according to the given standard deviations. Additionally, points
    are also sampled uniformly in the given range.

    Args:
        pcd: The point cloud tensor with shape (N, 3).
        stds: A list of standard deviations to compute the gaussian noise
            to obtain the points.
        num_points_per_std: A list with the number of points to sample for each
            standard deviation. The last number refers to points sampled uniformly
            in the given range (i.e., len(num_points_per_std) = len(stds) + 1).
        coords_range: The range for the points coordinates.
        device: The device for the sampled points. Defaults to "cpu".

    Returns:
        The sampled points with shape (M, 3).
    """
    coords = torch.empty(0, 3).to(device)
    num_points_pcd = pcd.shape[0]

    for sigma, num_points in zip(stds, num_points_per_std[:-1]):
        mul = num_points // num_points_pcd

        if mul > 0:
            coords_for_sampling = repeat(pcd, "n d -> (n r) d", r=mul).to(device)
        else:
            coords_for_sampling = torch.empty(0, 3).to(device)

        still_needed = num_points % num_points_pcd
        if still_needed > 0:
            weights = torch.ones(num_points_pcd, dtype=torch.float).to(device)
            indices_random = torch.multinomial(weights, still_needed, replacement=False)
            pcd_random = pcd[indices_random].to(device)
            coords_for_sampling = torch.cat((coords_for_sampling, pcd_random), dim=0)

        offsets = torch.randn(num_points, 3).to(device) * sigma
        coords_i = coords_for_sampling + offsets

        coords = torch.cat((coords, coords_i), dim=0)

    random_coords = torch.rand(num_points_per_std[-1], 3).to(device)
    random_coords *= coords_range[1] - coords_range[0]
    random_coords += coords_range[0]
    coords = torch.cat((coords, random_coords), dim=0)

    coords = torch.clip(coords, min=coords_range[0], max=coords_range[1])

    return coords


def knn(query: Tensor, target: Tensor, k: int) -> Tuple[Tensor, Tensor, Tensor]:
    """Perform Nearest Neighbours search.

    Args:
        query: The query points with shape ([B,] N, D).
        target: The target points with shape ([B,] M, D).
        k: The required numbers of neighbours.

    Returns:
        - The indices of the returned neighbours in the target cloud(s) with shape ([B,] N, K).
        - The collected neighbours with shape ([B,] N, K, D).
        - The euclidean distances to the returned neighbours with shape ([B,] N, K).
    """
    batched, [query, target] = batchify([query, target], 3)

    distances, indices, nns = knn_points(query, target, K=k, return_nn=True, return_sorted=False)
    distances = torch.sqrt(distances)

    if batched:
        [distances, indices, nns] = unbatchify([distances, indices, nns])

    return indices, nns, distances



def chamfer_t(prediction: Tensor, groundtruth: Tensor) -> Tensor:
    """Compute the chamfer distance "T".

    The result is computed as:
        - _, cd_pred2gt, cd_gt2pred, _, _ = chamfer(prediction, groundtruth, squared=True)
        - result = cd_pred2gt.mean(-1) + cd_gt2pred.mean(-1).

    Args:
        prediction: The source point cloud(s) with shape ([B,] NUM_POINTS, 3).
        groundtruth: The target point cloud(s) with shape ([B,] NUM_POINTS, 3).

    Returns:
        The computed chamfer distance "T".
    """
    _, cds_pred_gt_sq, cds_gt_pred_sq, _, _ = chamfer(prediction, groundtruth, squared=True)
    cds_pred_gt_sq = torch.mean(cds_pred_gt_sq, dim=-1)
    cds_gt_pred_sq = torch.mean(cds_gt_pred_sq, dim=-1)

    return cds_pred_gt_sq + cds_gt_pred_sq


def chamfer(
    predictions: Tensor,
    groundtruth: Tensor,
    squared: bool = True,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute the Chamfer Distance defined as in:

       Fan, H., Su, H., & Guibas, L. J. (2017).
       A point set generation network for 3d object reconstruction from a single image.
       In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 605-613).

    Args:
        prediction: The source point cloud(s) with shape ([B,] NUM_PTS_PRED, 3).
        groundtruth: The target point cloud(s) with shape ([B,] NUM_PTS_GT, 3).
        squared: If true return the squared euclidean distance.

    Returns:
        A tuple containing:
            - the chamfer distance with shape (B, ).
            - the accuracy, eg. point-wise distance from the prediction to the groundtruth with shape ([B,] NUM_PTS_PRED).
            - the completeness, eg. the distance from the groundtruth to the prediction with shape ([B,] NUM_PTS_GT).
            - the nearest neighbor indices from the prediction to the groundtruth with shape ([B,] NUM_PTS_PRED).
            - the nearest neighbor indices from the groundtruth to the prediction with shape ([B,] NUM_PTS_GT).
    """
    batched, [predictions, groundtruth] = batchify([predictions, groundtruth], 3)

    accuracy, indices_pred_gt, _ = knn_points(predictions, groundtruth)
    accuracy = accuracy.squeeze(-1)
    indices_pred_gt = indices_pred_gt.squeeze(-1)

    completeness, indices_gt_pred, _ = knn_points(groundtruth, predictions)
    completeness = completeness.squeeze(-1)
    indices_gt_pred = indices_gt_pred.squeeze(-1)

    if not squared:
        accuracy = sqrt(accuracy)
        completeness = sqrt(completeness)

    avg_accuracy = mean(accuracy, dim=-1)
    avg_completeness = mean(completeness, dim=-1)

    chamfer = avg_accuracy + avg_completeness

    if batched:
        chamfer, accuracy, completeness, indices_pred_gt, indices_gt_pred = unbatchify(
            [chamfer, accuracy, completeness, indices_pred_gt, indices_gt_pred]
        )

    return chamfer, accuracy, completeness, indices_pred_gt, indices_gt_pred



def f_score(
    predictions: Union[Tensor, None],
    groundtruth: Union[Tensor, None],
    dist_pred_gt: Union[Tensor, None] = None,
    dist_gt_pred: Union[Tensor, None] = None,
    threshold: float = 0.01,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute the F1-Score using the treshold as defined in:

    Knapitsch, A., Park, J., Zhou, Q. Y., & Koltun, V. (2017).
    Tanks and temples: Benchmarking large-scale scene reconstruction.
    ACM Transactions on Graphics (ToG), 36(4), 1-13.

    Args:
        predictions: the predicted point cloud(s) with shape ([B,] NUM_POINTS, 3).
        groundtruth: the groundtruth point cloud(s) with shape ([B,] NUM_POINTS, 3).
        dist_pred_gt (optional): per point distances from predictions to groundtruth
            with shape ([B,] NUM_POINTS). Defaults to None.
        dist_gt_pred (optional): per point distances from groundtruth to predictions
            with shape ([B,] NUM_PTS_GT). Defaults to None.
        threshold: the distance treshold to use. Defaults to 0.01.

    Returns:
        A Tuple with:
        - The fscore with shape ([B,]).
        - The precision with shape ([B,]).
        - The recall with shape ([B,]).
    """
    pred_gt = predictions is not None and groundtruth is not None
    distances = dist_pred_gt is not None and dist_gt_pred is not None
    error_msg = (
        "Only one couple between (predictions, grountruths) and "
        "(dist_pred_gt, dist_gt_pred) should be not None"
    )
    assert (not pred_gt and distances) or (pred_gt and not distances), error_msg

    if predictions is not None and groundtruth is not None:
        pred_copy = torch.clone(predictions)
        gt_copy = torch.clone(groundtruth)

        batched, [pred_copy, gt_copy] = batchify([pred_copy, gt_copy], 3)

        dist_precision, _, _ = knn_points(pred_copy, gt_copy)
        dist_precision = dist_precision.squeeze(-1)
        dist_precision = sqrt(dist_precision)

        dist_recall, _, _ = knn_points(gt_copy, pred_copy)
        dist_recall = dist_recall.squeeze(-1)
        dist_recall = sqrt(dist_recall)
    else:
        dist_pred_gt_copy = torch.clone(dist_pred_gt)  # type: ignore
        dist_gt_pred_copy = torch.clone(dist_gt_pred)  # type: ignore

        batched, [dist_precision, dist_recall] = batchify([dist_pred_gt_copy, dist_gt_pred_copy], 2)

    batch_size = len(dist_precision)
    f_scores = zeros(batch_size).to(dist_precision.device)
    recall = zeros(batch_size).to(dist_precision.device)
    precision = zeros(batch_size).to(dist_precision.device)

    num_samples_prec = dist_precision.shape[1]
    num_samples_rec = dist_recall.shape[1]

    precision = sum((dist_precision < threshold), dim=-1) / max(num_samples_prec, 1)
    recall = sum((dist_recall < threshold), dim=-1) / max(num_samples_rec, 1)

    prec_and_rec = recall + precision
    mask = prec_and_rec > 0

    f_scores[mask] = 2 * recall[mask] * precision[mask] / prec_and_rec[mask]

    if batched:
        f_scores, precision, recall = unbatchify([f_scores, precision, recall])

    return f_scores, precision, recall
