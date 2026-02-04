export NCCL_IB_DISABLE=1        # 完全禁用 IB/RoCE
export PATH="$HOME/.local/bin:$PATH"  # 添加 ~/.local/bin 到 PATH，使 torchrun 可用
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# Office_Products, Industrial_and_Scientific
for category in "Office"; do
    train_file=$(ls -f ./data/Amazon18/train/${category}_randompos_MQ*11.csv)
    eval_file=$(ls -f ./data/Amazon18/valid/${category}_randompos_MQ*11.csv)
    test_file=$(ls -f ./data/Amazon18/test/${category}_randompos_MQ*11.csv)
    info_file=$(ls -f ./data/Amazon18/info/${category}_randompos_MQ*11.txt)
    echo ${train_file} ${eval_file} ${info_file} ${test_file}
    
    python -m torch.distributed.run --nproc_per_node 8 --master_port=29509 \
            sft.py \
            --base_model ./base_model/Qwen2.5-1.5B-Instruct \
            --batch_size 1024 \
            --micro_batch_size 8 \
            --train_file ${train_file} \
            --eval_file ${eval_file} \
            --output_dir output_dir/Office/Qwen2.5-1.5B-Instruct_randompos_MQ\
            --wandb_project SFT_Qwen_Amazon18_Office \
            --wandb_run_name ${category}_$(date +%Y%m%d)_bs1024_seed42_Qwen2.5-1.5B-Instruct_randompos_MQ\
            --category ${category} \
            --train_from_scratch False \
            --seed 42 \
            --sid_index_path ./data/Amazon18/Office/Office.index_randompos5.MQ.json \
            --item_meta_path ./data/Amazon18/Office/Office.item.json \
            --freeze_LLM False
done
