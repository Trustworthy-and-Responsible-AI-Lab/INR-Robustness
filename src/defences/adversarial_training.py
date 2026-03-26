
    def train_adversarial(
        self,
        dataset_name: str,
        base_path: str,
        victim_model: str = "nft",
        at_type: str = "embedding",
        **kwargs
    ) -> Dict[str, str]:
        """
        Train a model with adversarial training defense.

        Args:
            dataset_name: 'mnist', 'fashion', or 'cifar'
            base_path: Base path for data and checkpoints
            victim_model: Base model type ('nft', 'nfn', 'dws', 'scalegmn', 'inr2vec')
            at_type: Adversarial training type:
                - 'embedding': Embedding-space AT (NFT, INR2Vec - models with encoder+classifier)
                - 'inr': INR/weight-space AT with ICOP projection (all models)
            **kwargs: Additional arguments:
                - eps: Perturbation bound (default: dataset-specific)
                - steps: PGD steps (default: 20)
                - alpha: Step size (default: 2*eps/steps)
                - lambda_adv: Adversarial loss weight (default: 0.5)
                - num_epochs: Training epochs (default: 100)
                - batch_size: Batch size (default: 64)
                - lr: Learning rate (default: 1e-4)
                - inr_config: Optional INR config for ablation
                - wandb_manager: Optional WandbManager

        Returns:
            Dict with checkpoint paths
        """
        from torch.optim import AdamW
        from torch.utils.data import DataLoader
        from basemodels.utils.nfn.data_utils import get_SirenAdnOriginalDataset
        from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures

        # Extract config
        inr_config = kwargs.get('inr_config', None)
        wandb_manager = kwargs.get('wandb_manager', None)

        path_config = PathConfig(base_path=base_path)

        # Get siren path
        siren_path = kwargs.get('siren_path', None)
        if siren_path is None and inr_config is not None:
            siren_path = inr_config.get_inr_path(base_path, dataset_name)

        # Setup directories
        defense_dir = path_config.get_basemodel_dir(model=victim_model, dataset=dataset_name, inr_config=inr_config, at_type=at_type)

        os.makedirs(defense_dir, exist_ok=True)

        # Dataset
        data_path = os.path.join(base_path, "raw")
        split_points = {"mnist": [55000, 60000], "fashion": [55000, 60000], "cifar": [45000, 50000]}
        dataset_split_points = split_points.get(dataset_name, [55000, 60000])
        siren_prefix = inr_config.prefix if inr_config else None

        train_dataset = get_SirenAdnOriginalDataset(
            siren_path=siren_path,
            siren_prefix=siren_prefix,
            data_path=data_path,
            split="train",
            split_points=dataset_split_points,
        )

        batch_size = kwargs.get('batch_size', 64)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)

        # AT Config
        at_config = ATConfig(
            eps=kwargs.get('eps', DEFAULT_EPS[dataset_name] if at_type == "inr" else DEFAULT_EPS_STD[dataset_name]),
            steps=kwargs.get('steps', 20),
            alpha=kwargs.get('alpha', None),
            lambda_adv=kwargs.get('lambda_adv', 0.5),
            random_start=kwargs.get('random_start', True),
        )
        if at_config.alpha is None:
            at_config.alpha = 2 * at_config.eps / at_config.steps

        # Load base model and create AT trainer
        device = kwargs.get('device', 'cuda')

        if at_type == "embedding":
            # Embedding-space AT for models with encoder+classifier architecture
            if victim_model not in ("nft", "inr2vec"):
                raise ValueError(f"Embedding AT only supports 'nft' and 'inr2vec', got '{victim_model}'")

            # Load the victim model using helper function
            victim_dict = self._load_victim_model(
                victim_model=victim_model,
                dataset_name=dataset_name,
                base_path=base_path,
                device=device,
                inr_config=inr_config,
                path_config=path_config,
                testloader=train_loader,
                at_type="embedding"
            )

            # Create unified model that takes wsfeat -> logits
            victim_wrapper = VictimWrapper(
                model_type=victim_model,
                model_dict=victim_dict,
                device=device
            )

            # Create AT trainer
            at_trainer = EmbeddingSpaceAT(victim_wrapper, at_config)

            # Optimizer (only classifier for embedding-space AT)
            # optimizer = AdamW(classifier.parameters(), lr=kwargs.get('lr', 1e-4))
            # model_to_save = {'encoder': encoder, 'classifier': classifier}
            optimizer = AdamW(victim_wrapper.parameters(), lr=kwargs.get('lr', 1e-4))
            model_to_save = {'victim_wrapper': victim_wrapper}

        elif at_type == "inr":
            # INR/weight-space AT with ICOP projection for any model type

            # Load the victim model using helper function
            victim_dict = self._load_victim_model(
                victim_model=victim_model,
                dataset_name=dataset_name,
                base_path=base_path,
                device=device,
                inr_config=inr_config,
                path_config=path_config,
                testloader=train_loader,
                at_type="inr"
            )

            # Create unified model that takes wsfeat -> logits
            victim_wrapper = VictimWrapper(
                model_type=victim_model,
                model_dict=victim_dict,
                device=device
            )

            # Create renderer for ICOP projection
            sidelen = 28 if dataset_name in ("mnist", "fashion") else 32
            c_out = 1 if dataset_name in ("mnist", "fashion") else 3
            # hidden_features = inr_config.width if inr_config else 32
            # hidden_layers = inr_config.depth if inr_config else 1
            # first_omega_0 = inr_config.scale if inr_config else 30.0

            # renderer = 
            # 
            # 
            # BatchedINRBuilder(
            #     sidelen=sidelen,
            #     c_out=c_out,
            #     hidden_features=32,
            #     hidden_layers=1,
            #     first_omega_0=30,
            #     hidden_omega_0=30,
            #     device=device,
            # )
            batched_renderer, initial_params = get_batch_inr(self.dataset_name)  # dset_type 매칭
            # import pdb; pdb.set_trace()
            # Create INR-space AT trainer
            # eps_img = kwargs.get('eps_img', at_config.eps)
            at_trainer = INRSpaceAT(
                model=victim_wrapper,
                config=at_config,
                renderer=batched_renderer,
                # eps_img=eps_img,
            )

            # Optimizer for INR-space AT (all trainable parameters)
            optimizer = AdamW(victim_wrapper.parameters(), lr=kwargs.get('lr', 1e-4))
            model_to_save = {'victim_wrapper': victim_wrapper}

        else:
            raise ValueError(f"Unknown AT type: '{at_type}'. Supported: 'embedding', 'inr'")

        # Training loop
        num_epochs = kwargs.get('num_epochs', 100)
        best_adv_acc = 0.0
        total_batches = len(train_loader)

        print(f"Starting adversarial training: {at_type} on {victim_model}")
        print(f"AT Config: eps={at_config.eps}, steps={at_config.steps}, lambda_adv={at_config.lambda_adv}")
        print(f"Training for {num_epochs} epochs, {total_batches} batches per epoch")
        print(f"Defense checkpoint will be saved to: {defense_dir}")
        import sys
        sys.stdout.flush()

        for epoch in range(num_epochs):
            at_trainer.train()
            epoch_metrics = {'total_loss': 0, 'clean_loss': 0, 'adv_loss': 0, 'clean_acc': 0, 'adv_acc': 0}
            num_batches = 0

            print(f"\n[Epoch {epoch+1}/{num_epochs}]")
            sys.stdout.flush()

            for batch_idx, batch in enumerate(train_loader):
                params, img, encoder_B, label = batch
                wsfeat = WeightSpaceFeatures(*params).to(device)
                img = img.to(device)
                encoder_B = encoder_B.to(device)
                label = label.to(device)

                # Both EmbeddingSpaceAT and INRSpaceAT use wsfeat-only train_step
                metrics = at_trainer.train_step(wsfeat, label, optimizer)

                for k, v in metrics.items():
                    epoch_metrics[k] += v
                num_batches += 1

                # Log every 10 batches
                if (batch_idx + 1) % 10 == 0 or batch_idx == 0:
                    avg_loss = epoch_metrics['total_loss'] / num_batches
                    avg_clean_acc = epoch_metrics['clean_acc'] / num_batches
                    avg_adv_acc = epoch_metrics['adv_acc'] / num_batches
                    print(f"  Batch {batch_idx+1}/{total_batches} - Loss: {avg_loss:.4f}, Clean: {avg_clean_acc:.4f}, Adv: {avg_adv_acc:.4f}")
                    sys.stdout.flush()

            # Average metrics
            for k in epoch_metrics:
                epoch_metrics[k] /= num_batches

            if wandb_manager is not None:
                wandb_manager.log({f"at/{k}": v for k, v in epoch_metrics.items()})
            print(f"Epoch {epoch+1}/{num_epochs} Summary - Loss: {epoch_metrics['total_loss']:.4f}, "
                f"Clean Acc: {epoch_metrics['clean_acc']:.4f}, Adv Acc: {epoch_metrics['adv_acc']:.4f}")
            sys.stdout.flush()

            # Save best model
            if epoch_metrics['adv_acc'] > best_adv_acc:
                best_adv_acc = epoch_metrics['adv_acc']
                save_dict = {
                    'config': at_config,
                    'epoch': epoch,
                    'adv_acc': best_adv_acc,
                    'at_type': at_type,
                    'victim_model': victim_model,
                }
                for name, model in model_to_save.items():
                    save_dict[name] = model.state_dict()
                torch.save(save_dict, os.path.join(defense_dir, "best.pt"))

        # Save final model
        save_dict = {
            'config': at_config,
            'epoch': num_epochs - 1,
            'at_type': at_type,
            'victim_model': victim_model,
        }
        for name, model in model_to_save.items():
            save_dict[name] = model.state_dict()
        torch.save(save_dict, os.path.join(defense_dir, "last.pt"))

        print(f"Adversarial training completed. Best adv acc: {best_adv_acc:.4f}")
        return {"checkpoint": os.path.join(defense_dir, "best.pt"), "adv_acc": best_adv_acc}
