"""文本编码器。B 表示句子数量，每句包含 77 个位置，每个位置有 512 个特征。"""

import numpy as np

from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight']
        self.position = weights['positional_embedding']
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            block = TransformerBlock(weights, prefix, heads=8)
            self.blocks.append(block)

        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']

    def embed(self, tokens):
        """课程提供的查表与位置编码，将 [B, 77] 转成 [B, 77, 512]。"""
        # tokens 里的每个整数是词表的行号，查表得到对应的 512 维向量。
        words = self.embedding[tokens]
        return words + self.position

    def __call__(self, tokens):
        """TODO-07 用每句的第一个结束标记 EOT 提取整句表示。"""
        encoded_tokens = self.embed(tokens)

        # causal=True 让每个位置只能看到自己与之前的位置。
        # 因此句末的 EOT 可以利用整句话，而不会读到后面的补零。
        for block in self.blocks:
            encoded_tokens = block(encoded_tokens, causal=True)

        encoded_tokens = self.post_norm(encoded_tokens)

        # 每句话长短不同，不能固定取第 77 个位置。
        # 例如 a blue car 的编号以 [49406, 320, 1746, 1615, 49407] 开头。
        # list.index 返回第一个匹配的下标，这里是 4（从 0 开始）。
        eot_id = 49407
        eot_positions = []
        for sentence_ids in tokens:
            token_ids = sentence_ids.tolist()
            eot_position = token_ids.index(eot_id)
            eot_positions.append(eot_position)

        # 先选出一整句的 77 行，再从中取出 EOT 所在的那一行。
        sentence_vectors = []
        for sentence_index, eot_position in enumerate(eot_positions):
            sentence_tokens = encoded_tokens[sentence_index]
            eot_vector = sentence_tokens[eot_position]
            sentence_vectors.append(eot_vector)

        # 按原来的句子顺序堆叠成 [B, 512]，再投影到与图像共用的特征空间。
        pooled_vectors = np.stack(sentence_vectors, axis=0)
        text_features = pooled_vectors @ self.projection

        # 每行除以自身长度。先限制最小分母，避免除零。
        squared_features = text_features * text_features
        squared_lengths = squared_features.sum(axis=1, keepdims=True)
        lengths = np.sqrt(squared_lengths)
        too_small = lengths < 1e-12
        lengths[too_small] = 1e-12
        return text_features / lengths
