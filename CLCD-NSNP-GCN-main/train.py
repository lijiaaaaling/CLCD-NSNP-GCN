import torch
import opt
from utils import eva
from torch.optim import Adam
import torch.nn.functional as F
from utils import *
import warnings
import numpy as np

warnings.filterwarnings('ignore')


def Train_model(model, data, adj, label):
    best_epoch = -1
    best_per = [0, 0, 0, 0]
    model_loss_result = []
    acc_list, nmi_list, ari_list, f1_list = [], [], [], []

    optimizer = Adam(model.parameters(), lr=opt.args.lr)
    device = torch.device("cuda" if opt.args.cuda else "cpu")
    aug_adj = torch.FloatTensor(np.eye(data.shape[0])).to(device)

    for epoch in range(opt.args.epoch):
        X1 = data
        X2 = data

        model.train()
        model.zero_grad()

        h1, b1 = model(X1, adj)
        h2, b2 = model(X2, aug_adj)

        h_mat = torch.matmul(h1, h2.T)

        h = (h1 + h2) / 2
        b = (b1 + b2) / 2

        loss_hmse = F.mse_loss(h_mat, construct_high_confidence_same_cluster_matrix(b))

        loss_community = info_nce_loss(b1.T, b2.T)
        loss_node = info_nce_loss_with_cluster_weight(h1, h2, b1, b2)
        model_loss = loss_community + loss_node + opt.args.beta * loss_hmse

        print('loss_hmse:{}'.format(loss_hmse),
              'loss_community:{}'.format(loss_community),
              'loss_node:{}'.format(loss_node))
        print('{} loss: {}'.format(epoch, model_loss))

        model_loss.backward()
        optimizer.step()

        model.eval()
        label_hat = b.argmax(dim=-1)
        acc, nmi, ari, f1 = eva(label, label_hat.data.cpu().numpy(), epoch)

        acc_list.append(acc)
        nmi_list.append(nmi)
        ari_list.append(ari)
        f1_list.append(f1)

        model_loss_result.append(model_loss.cpu().item())

        if acc > best_per[0]:
            best_epoch = epoch
            best_per[0] = acc
            best_per[1] = nmi
            best_per[2] = ari
            best_per[3] = f1

    print('Best result Epoch_{}'.format(best_epoch),
          ':acc {:.4f}'.format(best_per[0]),
          ', nmi {:.4f}'.format(best_per[1]),
          ', ari {:.4f}'.format(best_per[2]),
          ', f1 {:.4f}'.format(best_per[3]))

    avg_acc = np.mean(acc_list)
    max_acc = np.max(acc_list)

    avg_nmi = np.mean(nmi_list)
    max_nmi = np.max(nmi_list)

    avg_ari = np.mean(ari_list)
    max_ari = np.max(ari_list)

    avg_f1 = np.mean(f1_list)
    max_f1 = np.max(f1_list)

    print('\nEvaluation Metrics:')
    print('Average Accuracy: {:.4f}, Max Accuracy: {:.4f}'.format(avg_acc, max_acc))
    print('Average NMI: {:.4f}, Max NMI: {:.4f}'.format(avg_nmi, max_nmi))
    print('Average ARI: {:.4f}, Max ARI: {:.4f}'.format(avg_ari, max_ari))
    print('Average F1 Score: {:.4f}, Max F1 Score: {:.4f}'.format(avg_f1, max_f1))