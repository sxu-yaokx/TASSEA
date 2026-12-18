# 图注

module_ablation：HGNN四数据集的S/A/P组合；X+0为同宽零填充，左右两半分别P关/开。点与误差条为3个配对seed的均值±样本标准差，不作独立样本显著性标记。

beta_validation：固定完整输入logits与缓存概率，仅改变输出融合β；展示验证集3seed均值±样本标准差；测试集不参与选β。

hyperparameters_acc/macro_f1：验证集α、γ、d、K四组单因素曲线，点与误差条为三seed均值±样本SD。K系列固定Plus与本地编码器；Twitch K32因占用率检查未通过无数据点，曲线不填0，不更换算法。
