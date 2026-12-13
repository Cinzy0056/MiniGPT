import torch
from torch import nn

x = torch.ones(2, 3, 4)
model = nn.Linear(4, 1, bias=False)
# x->(2,3,1)

nn.init.zeros_(model.weight)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)


prediction = model(x)  # 每个位置的4个数字变成一个预测值
# 这里的 ones_like(xx) 是指用的是借用了 xx 的形状，但是里面全是 1
target = torch.ones_like(prediction)  # 希望每个预测值都是1
# 这里计算差的数值  平方  求平均值
loss = (prediction - target).square().mean()  # 算平均平方误差


print("学习前的权重：", model.weight)
print("学习前的预测：", prediction)

optimizer.zero_grad()
loss.backward()

print("计算出的梯度：", model.weight.grad)

optimizer.step()

print("学习后的权重：", model.weight)
print("学习后的预测：", model(x))

###
# 梯度：
# - Loss 是你目前所在的高度。
# - 梯度描述当前位置的上坡方向和陡峭程度。
# - 优化器根据梯度决定怎么往下走。
# - 学习率控制每一步的大小。
###

new_loss = (model(x) - target).square().mean()
print("形状", x.shape, "->", prediction.shape)
print("设备", x.device, "| CUDA 可用", torch.cuda.is_available())
print("更新前后的误差", round(loss.item(), 4), "->", round(new_loss.item(), 4))
