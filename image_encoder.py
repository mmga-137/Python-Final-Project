"""图像编码器，以及图像和文本共用的 Transformer 模块。

读图像流程时先看文件末尾的 ImageEncoder.__call__，再回头看每个模块。
形状中的 B 是一次输入的样本数，L 是序列长度，D 是每个位置的特征数。
例如两张图经过 embed 后是 [2, 50, 768]，其中每张图有 1 个 CLS 和 49 个图块。
"""

import math

import numpy as np


class LayerNorm:
    """课程提供的层归一化。每个位置单独计算均值和方差。"""

    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        # axis=-1 表示最后一维。keepdims=True 把这一维保留为 1，
        # 所以每个位置的 D 个特征都能减去该位置自己的均值。
        mean = x.mean(axis=-1, keepdims=True)
        centered = x - mean
        squared_deviations = centered * centered
        variance = squared_deviations.mean(axis=-1, keepdims=True)

        # 即使所有特征都相同，分母仍大于零。
        standard_deviation = np.sqrt(variance + 1e-5)
        normalized = centered / standard_deviation
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']
        self.qkv_bias = weights[prefix + '.in_proj_bias']
        self.out_weight = weights[prefix + '.out_proj.weight']
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        # 图像用 12 个头，文本用 8 个头。768 / 12 和 512 / 8 都是 64。
        self.head_dim = self.width // heads

    def split_heads(self, x):
        """TODO-02 把每个位置的特征分给多个注意力头。"""
        batch_size = x.shape[0]
        sequence_length = x.shape[1]

        # [样本, 位置, 特征] → [样本, 位置, 头, 每头特征]
        split_features = x.reshape(batch_size, sequence_length, self.heads, self.head_dim)

        # 将头放在位置之前，后面的矩阵乘法才会在每个头内比较各个位置。
        return split_features.transpose(0, 2, 1, 3)

    def __call__(self, x, causal=False):
        """TODO-03 根据位置之间的相关程度汇总信息，输入和输出均为 [B, L, D]。"""
        # 第 1 步。权重按 [输出维度, 输入维度] 存放，.T 转置后才能右乘。
        # 同一次矩阵乘法得到查询 Q、键 K 和值 V，最后一维长度为 3D。
        qkv = x @ self.qkv_weight.T + self.qkv_bias

        # 第 2 步。两个冒号分别保留所有样本和所有位置，只切最后的特征轴。
        # 切片包含起点，不包含终点。图像分支的三个区间分别是
        # [0, 768)、[768, 1536)、[1536, 2304)。
        query_end = self.width
        key_end = 2 * self.width
        queries = qkv[:, :, 0:query_end]
        keys = qkv[:, :, query_end:key_end]
        values = qkv[:, :, key_end:]

        # 第 3 步。每个头独立计算，形状都是 [B, 头数, L, 64]。
        queries = self.split_heads(queries)
        keys = self.split_heads(keys)
        values = self.split_heads(values)

        # 第 4、5 步。只交换 K 的最后两维，保留批次和头的顺序。
        # 每个头得到一个 L × L 矩阵。第 i 行表示位置 i 对各位置的关注分数。
        transposed_keys = keys.transpose(0, 1, 3, 2)
        dot_products = queries @ transposed_keys
        scale = math.sqrt(self.head_dim)
        scores = dot_products / scale

        # 第 6、7 步。只有文本分支限制可见范围，图像分支可看全部图块。
        # 例如位置 2 能看 0、1、2。把第 3 列起的分数设为极小值，
        # 这样它们在 softmax 后的权重就是 0。课程模型没有额外的补零掩码。
        if causal:
            sequence_length = x.shape[1]
            for position in range(sequence_length):
                first_hidden_position = position + 1
                scores[:, :, position, first_hidden_position:] = -1e9

        # 第 8～10 步。逐行做 softmax。先减去行最大值，避免取指数时溢出。
        row_maxima = scores.max(axis=-1, keepdims=True)
        shifted_scores = scores - row_maxima
        exponentials = np.exp(shifted_scores)
        row_sums = exponentials.sum(axis=-1, keepdims=True)
        attention_weights = exponentials / row_sums

        # 第 11 步。Q 和 K 决定权重，V 提供被加权的内容。
        context = attention_weights @ values

        # 第 12～14 步。先让同一位置的所有头排在一起，再合并回 D 维。
        context_by_position = context.transpose(0, 2, 1, 3)
        merged_heads = context_by_position.reshape(x.shape)
        return merged_heads @ self.out_weight.T + self.out_bias


class GELU:
    """课程提供的非线性激活函数，使用标准库 math.erf。"""

    def __call__(self, x):
        # 先展平，逐个计算误差函数，再恢复原来的数组形状。
        values = x.reshape(-1)
        activated = []
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))

        erf_values = np.array(activated, dtype='float32').reshape(x.shape)
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix + '.ln_1.weight'], weights[prefix + '.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix + '.ln_2.weight'], weights[prefix + '.ln_2.bias'])
        self.attention = MultiHeadAttention(weights, prefix + '.attn', heads)
        self.fc1_weight = weights[prefix + '.mlp.c_fc.weight']
        self.fc1_bias = weights[prefix + '.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix + '.mlp.c_proj.weight']
        self.fc2_bias = weights[prefix + '.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        """TODO-04 一个 Transformer 块包含注意力、前馈网络和两次残差相加。"""
        # 第一次残差。注意力在不同位置之间交换信息，原输入也保留下来。
        normalized_input = self.norm1(x)
        attention_output = self.attention(normalized_input, causal=causal)
        after_attention = x + attention_output

        # 前馈网络逐个位置处理。图像分支的特征维度依次为 768、3072、768。
        normalized_features = self.norm2(after_attention)
        hidden = normalized_features @ self.fc1_weight.T + self.fc1_bias
        activated = self.gelu(hidden)
        mlp_output = activated @ self.fc2_weight.T + self.fc2_bias

        # 第二次残差加回的是第一次残差的结果。
        return after_attention + mlp_output


class ImageEncoder:
    def __init__(self, weights):
        # 每个图块包含 3 × 32 × 32 个数，共用同一套 768 维投影权重。
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072)
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])

        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            block = TransformerBlock(weights, prefix, heads=12)
            self.blocks.append(block)

        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']

    def patchify(self, images):
        """TODO-01 将一批图片从 [B, 3, 224, 224] 切成 [B, 49, 3072]。"""
        batch_size = images.shape[0]

        # 224 = 7 × 32，分别把高度和宽度拆成图块编号与块内坐标。
        # 轴编号依次是 0 样本、1 通道、2 块行、3 块内行、4 块列、5 块内列。
        grid = images.reshape(batch_size, 3, 7, 32, 7, 32)

        # 把块行和块列放到一起，再把同一块的通道、行、列放到一起。
        # 省略这一步也能得到相同形状，但同一行会混入其他图块的像素。
        ordered_grid = grid.transpose(0, 2, 4, 1, 3, 5)

        # 7 × 7 = 49 个块，每块展平为 3 × 32 × 32 = 3072 个数。
        return ordered_grid.reshape(batch_size, 49, 3072)

    def embed(self, images):
        """TODO-05 每张图得到 50 个位置，每个位置有 768 个特征。"""
        patches = self.patchify(images)
        projected_patches = patches @ self.patch_weight.T

        # np.tile 的三个重复次数分别对应样本、位置和特征。
        # 只沿样本轴复制，每张图开始时都使用同一个训练好的 CLS 向量。
        batch_size = images.shape[0]
        cls_tokens = np.tile(self.cls, (batch_size, 1, 1))

        # axis=1 是位置轴。把 CLS 放在第 0 位，图块占第 1 到第 49 位。
        tokens = np.concatenate((cls_tokens, projected_patches), axis=1)

        # 每张图片都使用同一份 [50, 768] 的位置编码，保留图块的空间顺序。
        return tokens + self.position

    def __call__(self, images):
        """TODO-06 输入一批预处理好的图片，输出每张图的 512 维单位向量。"""
        tokens = self.embed(images)
        encoded_tokens = self.pre_norm(tokens)

        # 依次经过 12 层。每层都更新 CLS 和图块的内容，形状保持 [B, 50, 768]。
        for block in self.blocks:
            encoded_tokens = block(encoded_tokens)

        # 每次循环处理一张图。image_tokens 有 50 行、768 列。
        # 第 0 行是 CLS，已经汇集了图块信息。取整行就能得到全部 768 个特征。
        cls_vectors = []
        for image_tokens in encoded_tokens:
            cls_vector = image_tokens[0]
            cls_vectors.append(cls_vector)

        # 沿第 0 轴把各张图的向量叠成 [B, 768]，即使只有一张也保留批次轴。
        cls_batch = np.stack(cls_vectors, axis=0)
        normalized_cls = self.post_norm(cls_batch)

        # visual.proj 已按 [768, 512] 存放，直接右乘即可。
        image_features = normalized_cls @ self.projection

        # 每行单独计算欧氏长度。保留 [B, 1]，让每行的 512 个数除以自己的长度。
        squared_features = image_features * image_features
        squared_lengths = squared_features.sum(axis=1, keepdims=True)
        lengths = np.sqrt(squared_lengths)

        # 布尔数组标出接近零的分母，只替换这些位置，防止除零。
        too_small = lengths < 1e-12
        lengths[too_small] = 1e-12
        return image_features / lengths
