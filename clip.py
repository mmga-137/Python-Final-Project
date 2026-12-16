import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """课程提供的加载入口。读取已微调的模型权重和原始 BPE 合并规则。"""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        """从文件读取图片，预处理后交给图像编码器。"""
        pixels = self.preprocess_image(path)
        return self.image_encoder(pixels)

    def encode_text(self, text):
        """先把句子转为词元编号，再由文本编码器计算特征。"""
        token_ids = self.preprocess_text(text)
        return self.text_encoder(token_ids)

    def similarity(self, images, texts):
        """TODO-08 比较 N 张图片和 M 条文本，返回 N 行 M 列的分数矩阵。"""
        # 输入的每一行都是一个 512 维单位向量，所以点积等于余弦相似度。
        # .T 让每条文本占一列，@ 表示矩阵乘法。
        # [N, 512] 乘 [512, M] 得到 [N, M]。文搜图看一列，图搜文看一行。
        text_columns = texts.T
        similarity_scores = images @ text_columns
        return similarity_scores

    def contrastive_loss(self, images, texts):
        """TODO-09 对一批按顺序配对的图文计算双向对比损失，仅用于评估配对。"""
        # 第 i 张图与第 i 条文本配对，因此正确配对都在矩阵对角线上。
        similarities = self.similarity(images, texts)
        scale = np.exp(self.weights['logit_scale'])
        logits = similarities * scale

        # 原矩阵每行是一张图找文本。转置后每行是一条文本找图。
        direction_losses = []
        for direction in (logits, logits.T):
            # 每行减去该行的最大值，防止 exp 溢出。每行的概率分布不变。
            row_maxima = direction.max(axis=1, keepdims=True)
            shifted_scores = direction - row_maxima
            exponentials = np.exp(shifted_scores)
            row_totals = exponentials.sum(axis=1)

            # 正确配对的负对数概率 = log(本行指数之和) - 正确配对的分数。
            row_losses = []
            for row_index, total in enumerate(row_totals):
                correct_score = shifted_scores[row_index, row_index]
                log_total = math.log(float(total))
                row_loss = log_total - float(correct_score)
                row_losses.append(row_loss)

            mean_loss = sum(row_losses) / len(row_losses)
            direction_losses.append(mean_loss)

        # 先对每个方向的样本求平均，再让两个检索方向各占一半。
        return sum(direction_losses) / len(direction_losses)

    def rank(self, scores):
        """按相似度降序返回候选下标，分数相同的候选保持原来的先后顺序。"""
        order = list(range(len(scores)))

        def score_at(index):
            return float(scores[index])

        # 排列下标才能用它们找回照片和图注，原分数数组保持不变。
        order.sort(key=score_at, reverse=True)
        return np.array(order, dtype='int64')
