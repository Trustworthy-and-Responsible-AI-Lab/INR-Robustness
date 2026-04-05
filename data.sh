cd /workspace/INR-Robustness/assets/basemodels 
mkdir dws nfn nft inr2vec scalegmn
mkdir  dws/mnist
mkdir  nfn/mnist
mkdir  nft/mnist
mkdir  inr2vec/mnist
mkdir  scalegmn/mnist

rclone copy jayoung:INR-Robustness/assets/basemodels/dws/mnist/ dws/mnist -P
rclone copy jayoung:INR-Robustness/assets/basemodels/nfn/mnist/ nfn/mnist -P
rclone copy jayoung:INR-Robustness/assets/basemodels/inr2vec/mnist/ inr2vec/mnist -P
rclone copy jayoung:INR-Robustness/assets/basemodels/nft/mnist/ nft/mnist -P
rclone copy jayoung:INR-Robustness/assets/basemodels/scalegmn/mnist/ scalegmn/mnist -P