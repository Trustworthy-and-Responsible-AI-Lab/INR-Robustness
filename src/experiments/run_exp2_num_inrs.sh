set -x

device=$1
mkdir -p logs

# run all in series
# CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --name suites/exp2/num_inrs/exp2_num_inrs >> logs/exp_num_inrs.log 2>&1 


# run all in series (3 * 4 = 12 experiments)
for victim in dws nfn nft scalegmn
do
    for dataset in cifar fashion mnist
    do
        name="${victim}_${dataset}"
        CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --name suites/exp2/num_inrs/$name >> logs/$name.log 2>&1 
    done
done

