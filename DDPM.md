# DDPM
从观测数据到简单分布Encoder 反着Decoder
推理只需要Decoder
## 数学
复杂分布可以用多个高斯分布表示  
$P_\theta(x)=\int P(z) * P_\theta(x|z),P(z)\sim N(0,1)$   
期望$P_\theta(x)$和$P(x)$相似
## Encoder
向观测数据中加噪，直到$P(x)->$高斯分布  
### $x_t=\sqrt{1-\beta_t}*x_{t-1}+\sqrt{\beta_t}*\epsilon_{t-1}$
### $x_t\sim N(\sqrt{1-\beta}*x_{t-1},\beta_t)$
### $q(x_t|x_{t-1})=N(x_t;\sqrt(1-\beta_t)*x_{t-1},\beta_t I)$
$\beta_t$是超参数，随着t线性增大，趋近于1  
$x_t$可以直接根据$x_0,t$直接算出
### $x_t=\sqrt{\overline\alpha}*x_0+\sqrt{1-\overline\alpha}*\epsilon$
## Decoder
从一个高斯分布中采样，消除噪声，变成$P_\theta(x)$
### $p_\theta({x_{0:T}})=p(x_T)*p_\theta(x_{T-1}|x_T)*\cdots*p_\theta(x_1|x_0)$
已知$x_0$，反向生成确定性过程
### $q(x_{t-1}|x_t,x_0)=N( x_t; \frac{1}{\sqrt{\alpha_t}}(x_t-\frac{1-\alpha_t}{\sqrt{1-\overline\alpha_t}}\epsilon_t), \beta_t*\frac{1-\overline\alpha_{t-1}}{1-\overline\alpha_t}I )$
$\epsilon_t$是前向过程中的，是推导是把$x_0$带入得到的  
预测的就是$\epsilon_t$
### $x_{t-1}=\mu_\theta(x_t,t)+\sqrt{\sum_\theta(x_t,t)}*\epsilon$
### $\mu_\theta(x_t,x_0)=\frac{1}{\sqrt{\overline\alpha}}(\: x_t-\frac{\beta_t}{\sqrt{1-\overline\alpha_t}}*\epsilon_\theta(x_t,t)\: )$
## Loss
### $L_T=D_{KL}(q(x_T|x_0)\:||\: p_\theta(x_T))$
### $L_t=D_{KL}(q(x_t|x_{t+1},x_0)\:||\:p_\theta(x_t|x_{t+1}))\:for 1\leq t\leq T-1$
### $L_0=-\log p_\theta(x_0|x_1)$

$L_T$和$L_0$都是可以通过控制来使得不用管的，只用看$L_t $

### 实际上就是要两个高斯分布尽可能接近，控制方差相等，优化均值就可以了
### $\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}(x_t-\frac{1-\alpha_t}{\sqrt{1-\overline\alpha_t}}*\epsilon_\theta(x_t,t))$
## Train
### $ MSE\: of\: \epsilon \: and \: \epsilon_\theta $
### 对于给定的图片和时间$(x_0,t)$,前向可以直接算出$x_{t-1},x_t,\epsilon_t$,然后将$(x_0,t)$输入model,model输出$\epsilon_{\theta_t}$,
## Inference
## 给定$x_t,t$，network给出噪声，由噪声得到$x_{t-1}$,重复这个过程

## Details
### Time Embedding , 标准位置编码