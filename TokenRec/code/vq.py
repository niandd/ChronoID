import torch
import pandas as pd
import numpy as np
import csv
import torch.nn as nn
import dataset
import utils
import sys
import model
import train
from torch.utils.data import DataLoader, Dataset
import os
import json
from tqdm import tqdm


def learning(args):
    # hype-params
    lgn_dim = 64
    codebook_dim = 512
    device = torch.device("cuda:7" if True and torch.cuda.is_available() else "cpu")
    data_name = args.dataset
    lgn_name = 'randompos5-'+ data_name + '-' + str(lgn_dim)
    vq_name = 'MQ-' + lgn_name
    print('Process: VQ is working:', vq_name)

    # read lgn-embeddings
    # LightGCN = torch.load('../src/lgn/'+ lgn_name +'.pth.tar')
    # user_emb = LightGCN['embedding_user.weight']  # requires_grad = False
    # item_emb = LightGCN['embedding_item.weight']  # requires_grad = False
    
    raw_embeddings = np.load('../data/Office.emb-qwen-td-randompos5.npy', allow_pickle=True)
    # Extract and concatenate text and time embeddings
    combined_embeddings = []
    for row in raw_embeddings:
        # if row[-1] >= 1514764800:
            # continue
        text_emb = row[0]  # list
        time_emb = row[1]  # list
        # Concatenate into a list
        combined = text_emb + time_emb
        combined_embeddings.append(combined)
    
    # Convert to numpy array, then to tensor
    item_embeddings = np.array(combined_embeddings, dtype=np.float32)
    # item_emb = torch.from_numpy(item_embeddings)
    item_emb = torch.from_numpy(raw_embeddings.astype(np.float32))

    print('total number of items:', item_emb.shape[0])
    # print('total number of users:', user_emb.shape[0])
    


    # codebook initial
    if args.vq_model == 'RQ':
        user_vq = model.ResidualVQVAE(input_dim=user_emb.shape[1], dim=codebook_dim, n_embedding=args.n_token, m_book=args.n_book)
        item_vq = model.ResidualVQVAE(input_dim=item_emb.shape[1], dim=codebook_dim, n_embedding=args.n_token, m_book=args.n_book)
    elif args.vq_model == 'MQ':
        # user_vq = model.MQ(input_dim=user_emb.shape[1], dim=codebook_dim, n_embedding=args.n_token, m_book=args.n_book)
        item_vq = model.MQ(input_dim=item_emb.shape[1], dim=codebook_dim, n_embedding=args.n_token, m_book=args.n_book)   
    else:
        NotImplementedError

    # ---------------------- training -------------------------------
    # item vq
    item_vq_name = 'item-' + vq_name
    if args.train_vq is True:
        train.vqvae(item_vq, item_vq_name, device, item_emb, n_embedding=args.n_token, m_book=args.n_book)
    item_vq.load_state_dict(torch.load('../checkpoints/vq/' + item_vq_name + '.pth'))
    item_vq.to(device)

    # user vq
    # user_vq_name = 'user-' + vq_name
    # if args.train_vq is True:
    #     train.vqvae(user_vq, user_vq_name, device, user_emb, n_embedding=args.n_token, m_book=args.n_book)
    # user_vq.load_state_dict(torch.load('../checkpoints/vq/' + user_vq_name + '.pth'))
    # user_vq.to(device)
    
    # -------------------- output -------------------------
    # file_path = '../data/' + data_name + '/train.txt'
    # with open(file_path, 'r') as f:
        # data = f.readlines()
    
    # # 读取所有唯一的 item IDs
    # unique_items = set()
    # for line in data:
    #     items = line.strip().split()
    #     unique_items.update([int(x) for x in items])
    # unique_items = sorted(list(unique_items))

    unique_items = list(range(item_emb.shape[0]))  # [0, 1, 2, ..., n-1]

    
    # item_vq.eval()
    # # user_vq.eval()
    # # train_rec_dataset = dataset.RecDataset(data, user_emb, user_vq, item_emb, item_vq)
    # train_rec_dataset = dataset.RecDataset(data, None, None, item_emb, item_vq)
    # train_rec_loader = DataLoader(train_rec_dataset, batch_size=256, shuffle=False)

    # item_list = []
    # # user_list = []
    # for i, sample in enumerate(train_rec_loader):
    #     # user_id, user_cb_id, item_cb_id = sample
    #     item_cb_id = sample
    #     # user_list += user_cb_id
    #     item_list += item_cb_id

    # # data = {'user_cb_id': user_list, "item_cb_id": item_list}
    # data = {"item_cb_id": item_list}
    # df = pd.DataFrame(data)
    # df.to_csv('../data/'+data_name+'/train_codebook_item.txt')

    item_vq.eval()

    # Directly encode all unique items
    # item_emb_all = item_emb[unique_items].to(device)  # [n_unique_items, emb_dim]
    # with torch.no_grad():
        # item_vq_idx = item_vq.encode(item_emb_all)  # [n_unique_items, n_codebook]

    batch_size = 1000  # Process 1000 items per batch
    all_indices = []
    total_batches = (len(unique_items) + batch_size - 1) // batch_size
    for start in tqdm(range(0, len(unique_items), batch_size), 
                  total=total_batches, 
                  desc="Generating indices"):
        end = min(start + batch_size, len(unique_items))
        batch_emb = item_emb[start:end].to(device)
        
        with torch.no_grad():
            batch_idx = item_vq.encode(batch_emb)
        
        all_indices.append(batch_idx.cpu())  # Transfer back to CPU to release GPU memory
    item_vq_idx = torch.cat(all_indices, dim=0)

    # Create dictionary: item_id -> semantic_id
    item_dict = {}
    for i, item_id in enumerate(unique_items):
        vq_indices = item_vq_idx[i].tolist()  # Convert to list, e.g., [225, 88, 62]
        
        # Convert to ["a_225", "b_88", "c_62"] format
        semantic_id = []
        prefixes = ['a', 'b', 'c', 'd', 'e']  # If more codebooks, keep adding
        for j, idx in enumerate(vq_indices):
            semantic_id.append(f"<{prefixes[j]}_{idx}>")
        
        # Use string as key (JSON does not support int keys)
        item_dict[str(item_id)] = semantic_id
    
    # Save as JSON
    with open('../data/'+data_name+'.index_randompos5.MQ.json', 'w') as f:
        json.dump(item_dict, f)
    
    sys.exit()

    file_path = '../data/' + data_name + '/test.txt'
    with open(file_path, 'r') as f:
        data = f.readlines()
    test_rec_dataset = dataset.RecDataset(data, None, None, item_emb, item_vq)
    test_rec_loader = DataLoader(test_rec_dataset, batch_size=256, shuffle=False)

    item_list = []
    # user_list = []
    for i, sample in enumerate(test_rec_loader):
        # user_id, user_cb_id, item_cb_id = sample
        item_cb_id = sample
        # user_list += user_cb_id
        item_list += item_cb_id

    data = {"item_cb_id": item_list}
    df = pd.DataFrame(data)
    df.to_csv('../data/'+data_name+'/test_codebook_item.txt')


def learning_cold(args):
    
    data_name = args.dataset
    file_path = '../data/'+data_name+'/test.txt'
    test_data = pd.read_csv(file_path, header=None)
    shred = 7

    interaction_list = []
    for i in range(len(test_data)):
        ids = test_data.iloc[i, 0].split(" ")
        user = ids[0]
        items = ids[1:]
        interaction_list.append(len(items))
    interaction_list = np.array(interaction_list)
    cold = np.squeeze(np.argwhere(interaction_list <= shred))
    warm = np.squeeze(np.argwhere(interaction_list > shred))

    # hype-params
    lgn_dim = 64
    codebook_dim = 512
    device = torch.device("cuda:"+str(args.cuda) if True and torch.cuda.is_available() else "cpu")
    lgn_name = 'lgn-'+ data_name + '-' + str(lgn_dim)
    vq_name = 'MQ-' + lgn_name
    print('Process: VQ is working:', vq_name)

    # read lgn-embeddings
    LightGCN = torch.load('../src/lgn/'+ lgn_name +'.pth.tar')
    user_emb = LightGCN['embedding_user.weight']  # requires_grad = False
    item_emb = LightGCN['embedding_item.weight']  # requires_grad = False
    warm_user_emb = user_emb[warm]

    # cold_user_emb = user_emb[cold]
    # cold_item_emb = item_emb[cold]

    print('total number of warm users:', warm_user_emb.shape[0])


    # codebook initial
    if args.vq_model == 'RQ':
        user_vq = model.ResidualVQVAE(input_dim=user_emb.shape[1], dim=codebook_dim, n_embedding=args.n_token, m_book=args.n_book)
        item_vq = model.ResidualVQVAE(input_dim=item_emb.shape[1], dim=codebook_dim, n_embedding=args.n_token, m_book=args.n_book)
    elif args.vq_model == 'MQ':
        user_vq = model.MQ(input_dim=user_emb.shape[1], dim=codebook_dim, n_embedding=args.n_token, m_book=args.n_book)
        item_vq = model.MQ(input_dim=item_emb.shape[1], dim=codebook_dim, n_embedding=args.n_token, m_book=args.n_book)   
    else:
        NotImplementedError

    # ---------------------- training -------------------------------
    # item vq
    item_vq_name = 'item-' + vq_name
    if args.train_vq is True:
        train.vqvae_cold(item_vq, item_vq_name, device, item_emb, n_embedding=args.n_token, m_book=args.n_book)
    item_vq.load_state_dict(torch.load('../checkpoints/vq_cold/' + item_vq_name + '.pth'))
    item_vq.to(device)

    # user vq
    user_vq_name = 'user-' + vq_name
    if args.train_vq is True:
        train.vqvae_cold(user_vq, user_vq_name, device, warm_user_emb, n_embedding=args.n_token, m_book=args.n_book)
    user_vq.load_state_dict(torch.load('../checkpoints/vq_cold/' + user_vq_name + '.pth'))
    user_vq.to(device)
    
    # -------------------- output -------------------------
    # warm
    file_path = '../data/' + data_name + '_warm/train.txt'
    with open(file_path, 'r') as f:
        data = f.readlines()
    
    item_vq.eval()
    user_vq.eval()
    train_rec_dataset = dataset.RecDataset(data, user_emb, user_vq, item_emb, item_vq)
    train_rec_loader = DataLoader(train_rec_dataset, batch_size=256, shuffle=False)

    item_list = []
    user_list = []
    for i, sample in enumerate(train_rec_loader):
        user_id, user_cb_id, item_cb_id = sample
        user_list += user_cb_id
        item_list += item_cb_id

    data = {'user_cb_id': user_list, "item_cb_id": item_list}
    df = pd.DataFrame(data)
    df.to_csv('../data/'+data_name+'_warm/train_codebook.txt')


    file_path = '../data/' + data_name + '_warm/test.txt'
    with open(file_path, 'r') as f:
        data = f.readlines()
    test_rec_dataset = dataset.RecDataset(data, user_emb, user_vq, item_emb, item_vq)
    test_rec_loader = DataLoader(test_rec_dataset, batch_size=256, shuffle=False)

    item_list = []
    user_list = []
    for i, sample in enumerate(test_rec_loader):
        user_id, user_cb_id, item_cb_id = sample
        user_list += user_cb_id
        item_list += item_cb_id

    data = {'user_cb_id': user_list, "item_cb_id": item_list}
    df = pd.DataFrame(data)
    df.to_csv('../data/'+data_name+'_warm/test_codebook.txt')

    # cold
    file_path = '../data/' + data_name + '_cold/train.txt'
    with open(file_path, 'r') as f:
        data = f.readlines()
    
    item_vq.eval()
    user_vq.eval()
    train_rec_dataset = dataset.RecDataset(data, user_emb, user_vq, item_emb, item_vq)
    train_rec_loader = DataLoader(train_rec_dataset, batch_size=256, shuffle=False)

    item_list = []
    user_list = []
    for i, sample in enumerate(train_rec_loader):
        user_id, user_cb_id, item_cb_id = sample
        user_list += user_cb_id
        item_list += item_cb_id

    data = {'user_cb_id': user_list, "item_cb_id": item_list}
    df = pd.DataFrame(data)
    df.to_csv('../data/'+data_name+'_cold/train_codebook.txt')


    file_path = '../data/' + data_name + '_cold/test.txt'
    with open(file_path, 'r') as f:
        data = f.readlines()
    test_rec_dataset = dataset.RecDataset(data, user_emb, user_vq, item_emb, item_vq)
    test_rec_loader = DataLoader(test_rec_dataset, batch_size=256, shuffle=False)

    item_list = []
    user_list = []
    for i, sample in enumerate(test_rec_loader):
        user_id, user_cb_id, item_cb_id = sample
        user_list += user_cb_id
        item_list += item_cb_id

    data = {'user_cb_id': user_list, "item_cb_id": item_list}
    df = pd.DataFrame(data)
    df.to_csv('../data/'+data_name+'_cold/test_codebook.txt')