import torch

B = 2
T = 3
C = 4

n_head = 2
head_dim = C // n_head

# 创建1到24的数字
q = torch.arange(1, 25)

# 模拟Linear生成的Q
q = q.reshape(B, T, C)

print("原始形状：", q.shape)
print(q)

# 拆分多头
q = q.reshape(B, T, n_head, head_dim)

print("拆分之后：", q.shape)
print(q)

# 交换维度
q = q.transpose(1, 2)

print("交换之后：", q.shape)
print(q)

# 查看第一句话的第一个注意力头
print("第一个头：")
print(q[0, 0])

# 查看第一句话的第二个注意力头
print("第二个头：")
print(q[0, 1])
