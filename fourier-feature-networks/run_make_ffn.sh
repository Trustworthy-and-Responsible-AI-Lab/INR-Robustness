set -x

for name in mnist cifar fashion
do
    CUDA_VISIBLE_DEVICES=6 nohup python make_ffn.py --data_name $name > make_ffn_$name.log 
done