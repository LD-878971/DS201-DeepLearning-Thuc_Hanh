"""
ROUGE-L dựa trên dãy con chung dài nhất (LCS - Longest Common Subsequence):
    precision = LCS / số từ câu dịch
    recall    = LCS / số từ câu tham chiếu
    F1        = 2 * P * R / (P + R)
"""


def lcs_length(a, b):
    """Độ dài dãy con chung dài nhất của hai danh sách từ (quy hoạch động)."""
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[len(a)][len(b)]


def rouge_l(hyp, ref):
    """hyp, ref là danh sách từ. Trả về (precision, recall, f1)."""
    if len(hyp) == 0 or len(ref) == 0:
        return 0.0, 0.0, 0.0
    lcs = lcs_length(hyp, ref)
    if lcs == 0:
        return 0.0, 0.0, 0.0
    precision = lcs / len(hyp)
    recall = lcs / len(ref)
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def mean_rouge_l(hyps, refs):
    """ROUGE-L F1 trung bình theo câu (thang 0-1)."""
    scores = [rouge_l(h, r)[2] for h, r in zip(hyps, refs)]
    return sum(scores) / len(scores)


if __name__ == "__main__":
    # kiểm tra nhanh
    print(rouge_l("tôi yêu bạn".split(), "tôi yêu bạn".split()))   # (1.0, 1.0, 1.0)
    print(rouge_l("tôi bạn".split(), "tôi yêu bạn".split()))       # P=1.0, R=0.667
