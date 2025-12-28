set -x

for name in i2i-fd i2i-naive
do
    CUDA_VISIBLE_DEVICES=$1 python src/experiments/suite_runner.py --exp 1 --name $name --no-resume >> logs/exp_1_${name}.log 2>&1 
done
