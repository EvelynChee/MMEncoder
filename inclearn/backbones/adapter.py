import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal


class Adapter(nn.Module):
    def __init__(self,
                 d_model=None,
                 bottleneck=None,
                 dropout=0.0,
                 init_option="lora",
                 adapter_scalar="1.0",
                 adapter_layernorm_option="in"):
        super().__init__()
        self.n_embd = d_model if d_model is None else d_model
        self.down_size = bottleneck

        #_before
        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = None
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(self.down_size, self.n_embd)

        self.dropout = dropout
        if init_option == "bert":
            raise NotImplementedError
        elif init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
                nn.init.zeros_(self.up_proj.weight)
                nn.init.zeros_(self.down_proj.bias)
                nn.init.zeros_(self.up_proj.bias)
                
    def forward(self, x, add_residual=True, residual=None):

        residual = x if residual is None else residual
        if self.adapter_layernorm_option == 'in': #  none
            x = self.adapter_layer_norm_before(x)

        down = self.down_proj(x)
        down = self.non_linear_func(down)
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down)

        up = up * self.scale

        if self.adapter_layernorm_option == 'out': #  none
            up = self.adapter_layer_norm_before(up)

        if add_residual:
            output = up + residual
        else:
            output = up
        return output


class CrossModalExpert(nn.Module):
    def __init__(self,
                 modalities=[],
                 dims=[],
                 bottleneck=None,
                 dropout=0.0,
                 init_option="lora",
                 adapter_scalar="1.0",
                 adapter_layernorm_option="in"):
        super().__init__()
        
        if len(modalities) < 2:
            raise ValueError(
                f"At least 2 modalities needed for cross modality adapter"
            )
        
        self.down_size = bottleneck
        self.modalities = modalities

        #_before
        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = nn.ModuleDict({m: None for m in self.modalities})
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            for i, m in enumerate(self.modalities):
                self.adapter_layer_norm_before[m] = nn.LayerNorm(dims[i])

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.non_linear_func = nn.ReLU()
        self.down_proj = nn.ModuleDict({m: nn.Linear(dims[i], self.down_size) for i, m in enumerate(self.modalities)})
        self.up_proj = nn.ModuleDict({m: nn.Linear(self.down_size, dims[i]) for i, m in enumerate(self.modalities)})
        self.attn_weight = nn.ModuleDict({m: nn.Linear(self.down_size, 1) for i, m in enumerate(self.modalities)})
        
        self.dropout = dropout
        if init_option == "bert":
            raise NotImplementedError
        elif init_option == "lora":
            with torch.no_grad():
                for m in self.modalities:
                    nn.init.kaiming_uniform_(self.down_proj[m].weight, a=math.sqrt(5))
                    nn.init.zeros_(self.up_proj[m].weight)
                    nn.init.zeros_(self.down_proj[m].bias)
                    nn.init.zeros_(self.up_proj[m].bias)                    

    def forward(self, inputs, add_residual=True, residual={}):
        
        residual = {residual.get(m, inputs[m]) for m in self.modalities}
        if self.adapter_layernorm_option == 'in': #  none
            for m in self.modalities:
                inputs[m] = self.adapter_layer_norm_before[m](inputs[m])
        
        for m in self.modalities:        
            temp = self.non_linear_func(self.down_proj[m](inputs[m]))
            inputs[m] = nn.functional.dropout(temp, p=self.dropout, training=self.training)
        
        attns = {}
        for m in self.modalities:
            all_modalities = 0
            for m2 in self.modalities:
                if m2 != m:
                    all_modalities += inputs[m2].mean(dim=1, keepdims=True)
            attns[m] = F.tanh(self.attn_weight[m](inputs[m] + all_modalities))

        for m in self.modalities:
            inputs[m] = self.up_proj[m](inputs[m]) * attns[m]
            if self.adapter_layernorm_option == 'out': #  none
                inputs[m] = self.adapter_layer_norm_before[m](inputs[m])
            if add_residual:
                inputs[m] = inputs[m] + residual[m]
        
        return [inputs[m] for m in self.modalities]



# +
def weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
        nn.init.zeros_(m.bias)

class Gating(nn.Module):
    def __init__(self, in_dim, n_experts, top_k=2, noisy_gating=True):
        super(Gating, self).__init__()
        self.noisy_gating = noisy_gating
        self.top_k = top_k
        self.softplus = nn.Softplus()        
        self.softmax = nn.Softmax(dim=1)        
        self.w_gate = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 512, bias=False),
            nn.ReLU(),
            nn.Linear(512, n_experts, bias=False)
        )        

        if self.noisy_gating:
            self.w_noise = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, 512, bias=False),
                nn.ReLU(),
                nn.Linear(512, n_experts, bias=False)
            )
            nn.init.zeros_(self.w_noise[1].weight)
            nn.init.zeros_(self.w_noise[3].weight)
        self.experts_num = n_experts
        self.in_dim = in_dim
        
        self.register_buffer("mean", torch.tensor([0.0]))
        self.register_buffer("std", torch.tensor([1.0]))
        
        nn.init.kaiming_uniform_(self.w_gate[1].weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w_gate[3].weight, a=math.sqrt(5))
        
    def add_expert(self):
        self.experts_num += 1
        last_layer = self.w_gate[-1]
        new_layer = nn.Linear(512, self.experts_num, bias=False)
        nn.init.kaiming_uniform_(new_layer.weight, a=math.sqrt(5))
        new_layer.weight.data[:-1] = last_layer.weight.data
        self.w_gate[-1] = new_layer      
        
        if self.noisy_gating:
            self.w_noise = nn.Parameter(torch.zeros(self.in_dim, self.experts_num), requires_grad=True)

    def _dispatch(self, inp, batch_index, part_sizes):
        """Create one input Tensor for each expert.
        The `Tensor` for a expert `i` contains the slices of `inp` corresponding
        to the batch elements `b` where `gates[b, i] > 0`.
        Args:
          inp: a `Tensor` of shape "[batch_size, <extra_input_dims>]`
        Returns:
          a list of `num_experts` `Tensor`s with shapes
            `[expert_batch_size_i, <extra_input_dims>]`.
        """

        # assigns samples to experts whose gate is nonzero
        # expand according to batch index so we can just split by _part_sizes

        x = inp.reshape(inp.shape[0], -1)
        inp_exp = x[batch_index].squeeze(1)
        inp_exp = torch.split(inp_exp, part_sizes, dim=0)
        return [x.view(x.shape[0], *inp.shape[1:]) for x in inp_exp]

    def _combine(self, expert_out, gates, batch_index, multiply_by_gates=True, nonzero_gates=None):
        """Sum together the expert output, weighted by the gates.
        The slice corresponding to a particular batch element `b` is computed
        as the sum over all experts `i` of the expert output, weighted by the
        corresponding gate values.  If `multiply_by_gates` is set to False, the
        gate values are ignored.
        Args:
          expert_out: a list of `num_experts` `Tensor`s, each with shape
            `[expert_batch_size_i, <extra_output_dims>]`.
          multiply_by_gates: a boolean
        Returns:
          a `Tensor` with shape `[batch_size, <extra_output_dims>]`.
        """
        # apply exp to expert outputs, so we are not longer in log space
        
        for e in expert_out:
            if e.shape[0] != 0:
                extra_dims = e.shape[1:]
                break

        x = [e.view(e.shape[0], math.prod(extra_dims)) for e in expert_out]
        stitched = torch.cat(x, 0)

        if multiply_by_gates:
            stitched = stitched.mul(nonzero_gates)  # weight

        zeros = torch.zeros(gates.size(0), math.prod(extra_dims), device=stitched.device)
        # combine samples that have been processed by the same k experts

        combined = zeros.index_add(0, batch_index, stitched.float())
        # back to log space
        combined = combined.view(combined.shape[0], *extra_dims)
        return combined

    def _expert_to_gates(self):
        """Gate values corresponding to the examples in the per-expert `Tensor`s.
        Returns:
          a list of `num_experts` one-dimensional `Tensor`s with type `tf.float32`
              and shapes `[expert_batch_size_i]`
        """
        # split nonzero gates for each expert
        return torch.split(self._nonzero_gates, self._part_sizes, dim=0)

    def _noisy_top_k_gating(self, x, train, noise_epsilon=1e-2):
        """Noisy top-k gating.
          See paper: https://arxiv.org/abs/1701.06538.
          Args:
            x: input Tensor with shape [batch_size, input_size]
            train: a boolean - we only add noise at training time.
            noise_epsilon: a float
          Returns:
            gates: a Tensor with shape [batch_size, num_experts]
            load: a Tensor with shape [num_experts]
        """
        clean_logits = self.w_gate(x)
        if self.noisy_gating and train:
            raw_noise_stddev = self.w_noise(x) 
            noise_stddev = ((self.softplus(raw_noise_stddev) + noise_epsilon))
            noisy_logits = clean_logits + (torch.randn_like(clean_logits) * noise_stddev)
            logits = noisy_logits
        else:
            logits = clean_logits
        # calculate topk + 1 that will be needed for the noisy gates
        top_logits, top_indices = logits.topk(min(self.top_k + 1, self.experts_num), dim=1)
        top_k_logits = top_logits[:, :self.top_k]
        top_k_indices = top_indices[:, :self.top_k]
        top_k_gates = self.softmax(top_k_logits)

        zeros = torch.zeros_like(logits)
        gates = zeros.scatter(1, top_k_indices, top_k_gates)
        if self.noisy_gating and self.top_k < self.experts_num and train:
            load = (self._prob_in_top_k(clean_logits, noisy_logits, noise_stddev, top_logits)).sum(0)
        else:
            load = self._gates_to_load(gates)
        return gates, load
    
    def _prob_in_top_k(self, clean_values, noisy_values, noise_stddev, noisy_top_values):
        """Helper function to NoisyTopKGating.
        Computes the probability that value is in top k, given different random noise.
        This gives us a way of backpropagating from a loss that balances the number
        of times each expert is in the top k experts per example.
        In the case of no noise, pass in None for noise_stddev, and the result will
        not be differentiable.
        Args:
        clean_values: a `Tensor` of shape [batch, n].
        noisy_values: a `Tensor` of shape [batch, n].  Equal to clean values plus
          normally distributed noise with standard deviation noise_stddev.
        noise_stddev: a `Tensor` of shape [batch, n], or None
        noisy_top_values: a `Tensor` of shape [batch, m].
           "values" Output of tf.top_k(noisy_top_values, m).  m >= k+1
        Returns:
        a `Tensor` of shape [batch, n].
        """
        batch = clean_values.size(0)
        m = noisy_top_values.size(1)
        top_values_flat = noisy_top_values.flatten()

        threshold_positions_if_in = torch.arange(batch, device=clean_values.device) * m + self.top_k
        threshold_if_in = torch.unsqueeze(torch.gather(top_values_flat, 0, threshold_positions_if_in), 1)
        is_in = torch.gt(noisy_values, threshold_if_in)
        threshold_positions_if_out = threshold_positions_if_in - 1
        threshold_if_out = torch.unsqueeze(torch.gather(top_values_flat, 0, threshold_positions_if_out), 1)
        normal = Normal(self.mean, self.std)

        prob_if_in = normal.cdf((clean_values - threshold_if_in)/noise_stddev)
        prob_if_out = normal.cdf((clean_values - threshold_if_out)/noise_stddev)
        prob = torch.where(is_in, prob_if_in, prob_if_out)
        return prob    
    
    def _gates_to_load(self, gates):
        """Compute the true load per expert, given the gates.
        The load is the number of examples for which the corresponding gate is >0.
        Args:
        gates: a `Tensor` of shape [batch_size, n]
        Returns:
        a float32 `Tensor` of shape [n]
        """
        return (gates > 0).sum(0)
    
    def forward(self, input_emb, train=False):
        x = [F.normalize(emb, dim=-1) for emb in input_emb]
        
        if len(x) < 1:
            raise ValueError(
                f"At least 1 modality needed for input"
            )
        
        if x[0].dim() == 3:
            x = [emb.mean(dim=1) for emb in x]
            
        x = torch.cat(x, dim=1)
        bs = x.shape[0]
        
        gates, load = self._noisy_top_k_gating(x, train)
        
        sorted_experts, index_sorted_experts = torch.nonzero(gates).sort(0)        
        _, expert_index = sorted_experts.split(1, dim=1)
        batch_index = torch.nonzero(gates)[index_sorted_experts[:, 1], 0]

        part_sizes = (gates > 0).sum(0).tolist()
        # expand gates to match with self._batch_index
        gates_exp = gates[batch_index.flatten()]
        nonzero_gates = torch.gather(gates_exp, 1, expert_index)        
        
        return part_sizes, gates, batch_index, nonzero_gates
    
    def dispatch(self, inputs, batch_index, part_sizes):
        outputs = []
        for input in inputs:
            if input is None:
                output.append(None)
            else:
                outputs.append(self._dispatch(input, batch_index, part_sizes))
        
        return outputs
    

    def combine(self, inputs, gates, batch_index, nonzero_gates):
        outputs = []
        for input in inputs:
            outputs.append(self._combine(input, gates, batch_index, nonzero_gates=nonzero_gates))
        
        return outputs
# -


