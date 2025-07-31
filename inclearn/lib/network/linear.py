import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from inclearn.lib import distance as distance_lib


# +
def reduce_proxies(similarities, proxy_per_class):
    # shape (batch_size, n_classes * proxy_per_class)
    n_classes = similarities.shape[1] / proxy_per_class
    assert n_classes.is_integer(), (similarities.shape[1], proxy_per_class)
    n_classes = int(n_classes)
    bs = similarities.shape[0]

    simi_per_class = similarities.view(bs, n_classes, proxy_per_class)
    attentions = F.softmax(simi_per_class, dim=-1)
    return (simi_per_class * attentions).sum(-1)
            
class LSCLinear(torch.nn.Module):
    def __init__(self, in_features, out_features, K=1):
        super(LSCLinear, self).__init__()
        self.K = K
        self.out_features = out_features
        self.in_features = in_features
        
        self.weight = torch.nn.Parameter(torch.Tensor(self.K*out_features, in_features))
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        
#         nn.init.kaiming_normal_(self.weight, nonlinearity="linear")
        
    def forward(self, x):
        # B x out x K
#         raw_similarities = F.linear(F.normalize(x, p=2, dim=1), F.normalize(self.weight, p=2, dim=1))
        raw_similarities = -distance_lib.stable_cosine_distance(F.normalize(x, dim=-1), F.normalize(self.weight, dim=-1))
        if self.K > 1:
            similarities = reduce_proxies(raw_similarities, self.K)
        else:
            similarities = raw_similarities
        return similarities
    
class SplitLSCLinear(torch.nn.Module):
    def __init__(self, in_features, out_features, device, K=1):
        super(SplitLSCLinear, self).__init__()
        self.device = device
        # in_features: d, out_features1: old classes, out_features2: new classes
        self.fc1 = LSCLinear(in_features, out_features, K).to(self.device)
        self.fc2 = None
        self.K = K
        
        self.in_features = in_features
        self.out_features1 = out_features*self.K
        self.out_features2 = None
        
        self.factor = torch.nn.Parameter(torch.tensor(1.))
        
        self.to(self.device)
        
    def add_class(self, n_classes):
#         if self.fc1 is None:
#             self.fc1 = LSCLinear(self.in_features, n_classes, self.K).to(self.device)
#             self.out_features1 = n_classes*self.K
            
        if self.fc2 is None:
            self.fc1.weight.requires_grad = False
            
            self.fc2 = LSCLinear(self.in_features, n_classes, self.K).to(self.device)
            self.out_features2 = n_classes*self.K
            
        else:
            new_fc1 = LSCLinear(self.in_features, (self.out_features1+self.out_features2)//self.K, self.K).to(self.device)
            new_fc1.weight.data[:self.out_features1] = self.fc1.weight.data 
            new_fc1.weight.data[self.out_features1:] = self.fc2.weight.data
            self.fc1 = new_fc1            
            self.fc1.requires_grad_(False)
            
            self.fc2 = LSCLinear(self.in_features, n_classes, self.K).to(self.device)
            self.fc2.requires_grad_(True)
            self.factor.requires_grad_(True)
            
            self.out_features1 += self.out_features2
            self.out_features2 = n_classes*self.K
            
            
    def forward(self, x):
        out = self.fc1(x)
        if self.fc2 is not None:
            out2 = self.fc2(x)
            out = torch.cat((out, out2), dim=1) #concatenate along the channel
            
        out = self.factor * out
            
        return out


# -

class CosineLinear(nn.Module):
    def __init__(self, in_features, out_features, nb_proxy=1, to_reduce=False, sigma=True):
        super(CosineLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features * nb_proxy
        self.nb_proxy = nb_proxy
        self.to_reduce = to_reduce
        self.weight = nn.Parameter(torch.Tensor(self.out_features, in_features))
        if sigma:
            self.sigma = nn.Parameter(torch.Tensor(1))
        else:
            self.register_parameter('sigma', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.sigma is not None:
            self.sigma.data.fill_(1)
    
    def reset_parameters_to_zero(self):
        self.weight.data.fill_(0)

    def forward(self, input):
        out = F.linear(F.normalize(input, p=2, dim=1), F.normalize(self.weight, p=2, dim=1))

        if self.to_reduce:
            # Reduce_proxy
            out = reduce_proxies(out, self.nb_proxy)

        if self.sigma is not None:
            out = self.sigma * out

        return out
    
    def forward_reweight(self, input, cur_task, alpha=0.1, beta=0.0, inc=10, out_dim=768, use_init_ptm=False):
        if isinstance(inc, int):
            inc = [inc] * cur_task
            
        for i in range(cur_task + 1):
            start_cls = sum(inc[:i]) if i > 0 else 0
            end_cls = sum(inc[:i+1])
            
            out = 0.0
            for j in range((self.in_features // out_dim)):
                # PTM feature
                if use_init_ptm and j == 0:
                    input_ptm = F.normalize(input[:, 0:out_dim], p=2, dim=1)
                    weight_ptm = F.normalize(self.weight[start_cls:end_cls, 0:out_dim], p=2, dim=1)
                    out_ptm = beta * F.linear(input_ptm, weight_ptm)
                    out += out_ptm
                    continue

                input1 = F.normalize(input[:, j*out_dim:(j+1)*out_dim], p=2, dim=1)
                weight1 = F.normalize(self.weight[start_cls:end_cls, j*out_dim:(j+1)*out_dim], p=2, dim=1)
                if use_init_ptm:
                    if j != (i+1):
                        out1 = alpha * F.linear(input1, weight1)
                        out1 /= cur_task
                    else:
                        out1 = F.linear(input1, weight1)
                else:
                    if j != i:
                        out1 = alpha * F.linear(input1, weight1)
                        out1 /= cur_task
                    else:
                        out1 = F.linear(input1, weight1)

                out += out1
            
            if i == 0:
                out_all = out
            else:
                out_all = torch.cat((out_all, out), dim=1) if i != 0 else out
                
        if self.to_reduce:
            # Reduce_proxy
            out_all = reduce_proxies(out_all, self.nb_proxy)

        if self.sigma is not None:
            out_all = self.sigma * out_all
        
        return out_all


