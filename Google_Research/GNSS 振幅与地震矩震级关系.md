# **高频 GNSS 峰值位移与地震矩震级标度律的深度综述：从经验公式到物理模型**

## **1. 引言：地震监测范式的物理边界与革新**

在现代地震学与防灾减灾工程的宏大叙事中，对地震震级（Magnitude）的快速、准确测定始终占据着核心地位。这一参数不仅是科学描述地震释放能量大小的基石，更是海啸预警系统（Tsunami Early Warning Systems, TEWS）和地震早期预警系统（Earthquake Early Warning, EEW）启动响应机制的“扳机”。然而，随着人类对巨型地震（Megathrust Earthquakes，如 $M_w 9.0$ 级）认知深度的增加，传统地震监测手段的物理局限性日益凸显。

长久以来，地震监测主要依赖于测量地表运动速度的宽频带地震计和测量加速度的强震仪。这些基于惯性原理（Inertial-based）的仪器在记录高频地动信号方面表现卓越，能够精确捕捉峰值地面加速度（PGA）和峰值地面速度（PGV）1。然而，当面对矩震级 $M_w > 7.5$ 甚至 $M_w > 9.0$ 的特大地震事件时，惯性观测手段遭遇了难以逾越的物理瓶颈——“震级饱和”（Magnitude Saturation）与“基线漂移”（Baseline Drift）。

震级饱和现象的本质在于，传统算法往往基于P波初动后最初几秒（通常为3-4秒）的信息来推断整个地震的规模。对于中小地震，这几秒钟足以包含震源破裂的主要信息；但对于破裂持续时间长达数分钟、破裂长度延伸数百公里的巨大地震（如 2011 年日本 Tohoku-Oki 地震或 2004 年苏门答腊-安达曼地震），最初几秒的辐射能量仅是冰山一角。仅凭此时段的信息，无法区分一个正在发展的 $M_w 9.0$ 地震与一个即将结束的 $M_w 7.0$ 地震，导致震级估算值往往停留在 7.5 至 8.0 之间，严重低估了实际破坏潜力 3。另一方面，强震仪在遭受近场剧烈晃动时，仪器极易发生微小的倾斜或旋转。这种机械扰动在加速度记录积分转换为位移的过程中，会引入随时间呈二次方增长的非物理低频漂移，使得永久同震位移（Permanent Coseismic Displacement）——这一反映地震矩大小的关键参数——被彻底掩盖，无法通过单纯的数据后处理精确恢复 2。

正是在这一背景下，基于全球导航卫星系统（GNSS）的高频（High-Rate, HR，通常指采样率 $\ge 1$ Hz）地震大地测量学（Seismogeodesy）应运而生。GNSS 作为一种非惯性观测技术，直接在地球中心坐标系（ECEF）下测量测站的三维坐标变化。它不仅能够记录地震波传播过程中的动态振荡，更能“零漂移”地捕捉到地壳发生的永久静态形变。物理理论指出，地表的峰值位移（Peak Ground Displacement, PGD）与震源的地震矩 $M_0$ 之间存在内秉的线性比例关系。这使得 PGD 成为攻克震级饱和难题的“银弹”。

本文旨在详尽梳理和剖析过去十余年间，国际学界关于地震矩震级与 GNSS PGD 及震源距离之间关系的经验公式研究。我们将从物理机制出发，深入解析 Crowell et al. (2013)、Melgar et al. (2015)、Ruhl et al. (2019) 及 Goldberg et al. (2021) 等里程碑式工作的数学模型与参数演变；对比分析全球模型与针对印度尼西亚、中国青藏高原等特定构造区的区域模型差异；并探讨数据处理策略（如 PPP 与变分法）对模型精度的影响，最终展望其在下一代多灾种预警系统中的应用前景。

## **2. 理论基础：位移场与地震矩的物理联系**

### **2.1 地震矩定义的几何蕴含**

要理解 PGD 与震级之间的标度律，必须回归到地震矩 $M_0$ 的物理定义：

$$M_0 = \mu A \bar{D}$$

其中，$\mu$ 为地壳介质的剪切模量（通常取 $30-33$ GPa），$A$ 为断层破裂面积，$\bar{D}$ 为断层面上的平均滑移量。矩震级 $M_w$ 与地震矩的对数呈线性关系：

$$M_w = \frac{2}{3} \log_{10}(M_0) - 6.07$$

这一经典关系（Kanamori, 1977）表明，震级每增加 1 个单位，地震矩增加约 32 倍；震级每增加 2 个单位，地震矩增加 1000 倍。  
在地表观测点，无论是静态的同震形变还是动态的位移波形，其振幅在理论上都由断层滑移量 $D$ 线性驱动，并受断层几何尺度 $A$ 及观测距离 $R$ 的调制。对于近场观测，当观测距离远小于断层尺度时，地表位移直接反映了局部的断层滑移；而对于远场观测，位移场则表现为点源近似下的衰减特征。因此，可以预期地表峰值位移 PGD 的对数值 $\log(PGD)$ 与矩震级 $M_w$ 之间应存在强线性的正相关关系。这构成了所有经验公式的物理基石 1。

### **2.2 频率响应与非饱和特性**

与速度（PGV）或加速度（PGA）不同，位移通过对速度的时间积分获得，本质上是一个低通滤波器。这种积分过程压制了高频的散射和随机性，增强了与低频能量（即地震矩释放过程）相关的长周期信号权重。大地震的主要能量释放集中在长周期段（数十秒至数百秒），这一频段恰好是 GNSS 观测的优势区间，却是传统宽频带地震计（受限于转角频率）和强震仪（受限于基线噪声）的劣势区间。因此，GNSS PGD 能够在 $M_w 9.0$ 甚至更大的地震中保持与震级的线性增长，而不出现“削头”或饱和现象 1。

## **3. 全球核心标度律模型的演进史**

自 2011 年 Tohoku-Oki 地震爆发以来，高频 GNSS 数据的可用性经历了爆发式增长，推动了 PGD 标度律研究从初步验证走向成熟应用。以下四个阶段的研究代表了这一领域的演进脉络。

### **3.1 概念验证期：Crowell et al. (2013) 的开创性工作**

在 2011 年东日本大地震之后，Crowell 等人率先利用该地震及 2003 年 Tokachi-Oki ($M_w 8.3$)、2010 年 El Mayor-Cucapah ($M_w 7.2$) 等 5 个大震的“地震大地测量”（Seismogeodetic）组合波形，建立了早期的 PGD 标度律 1。

该研究的核心贡献在于证明了通过卡尔曼滤波融合强震仪的高频数据和 GNSS 的低频数据，可以获得宽频带的高精度位移，且 PGD 与震级之间存在如下形式的关系：

$$\log_{10}(PGD) = A + B \cdot M_w + C \cdot M_w \cdot \log_{10}(R)$$

其中引入交叉项 $M_w \cdot \log_{10}(R)$ 的物理假设是：震级越大的地震，其衰减特性可能与小地震不同（幅度相关的衰减）。这种形式试图捕捉近场、中场和远场辐射项相对强度的变化 9。尽管当时的样本量有限，但该研究确立了 $B$ 系数约为 1.5（基于厘米单位时的特定拟合结果），初步验证了 GNSS 在大震级估算中的可行性。

### **3.2 实时应用标准化：Melgar et al. (2015)**

随着实时 GNSS 处理技术的进步，Melgar 等人将数据集扩展到 10 个中强震到大震事件，并提出了一个更加简洁、鲁棒，且专为实时系统设计的非饱和震级估算器。这一模型在后来的 ShakeAlert 等预警系统中得到了广泛测试 1。

Melgar 模型摒弃了复杂的交叉项，回归了更符合点源辐射理论的形式：

$$\log_{10}(PGD) = A + B \cdot M_w + C \cdot \log_{10}(R)$$

在此模型中，距离 $R$ 采用了震源距（Hypocentral Distance）。基于全球数据集的回归得出的系数（PGD 单位：米）具有重要的物理意义：

* **震级系数 $B \approx 1.0$**：这与理论预期高度一致（即位移振幅随地震矩指数增长）。  
* **距离系数 $C \approx -0.14$**：反映了体波和面波混合传播时的几何扩散特征。

Melgar et al. (2015) 的研究还特别指出，PGD 的计算不需要复杂的断层反演或震源机制解，仅需统计三分量位移向量模的最大值，计算延迟仅取决于数据传输延迟，非常适合争分夺秒的预警场景。其回顾性分析表明，对于 Tohoku-Oki 这样的 $M_w 9.0$ 地震，该算法能在震后 50-90 秒内锁定准确震级，完全避免了传统算法的饱和 9。

### **3.3 大数据修正：Ruhl et al. (2019) 的全球基准**

Ruhl 等人建立了一个包含 29 个全球大地震（$M_w 6.0 - 9.0$）和 1000 km 范围内高频 GNSS 波形的综合数据库。这是截至 2019 年最为全面、经过人工质量控制的 GNSS 强震数据集 11。

该研究针对以往模型中数据分布不均的问题（即小震级数据多、远场数据多，大震级近场数据极度稀缺），引入了网格加权方案。通过对 $\log R$ 和 $\log PGD$ 空间进行网格化加权，消除了统计偏差。Ruhl 等人提出的更新版标度律重新引入了震级与距离的耦合项，被认为是目前全球通用的基准模型：

$$\log_{10}(PGD) = A + B \cdot M_w + C \cdot M_w \cdot \log_{10}(R)$$

其回归系数（详见后文表 1）进一步修正了 Melgar 模型的偏差，特别是在远场预测精度上有了显著提升。该研究还明确指出，简单的经验公式在极近场（震中距趋近于 0）会失效，因为物理上位移不可能无限大，而是受限于断层最大滑移量 11。

### **3.4 走向精细化 GMM：Goldberg et al. (2021)**

随着研究的深入，简单的“点源”假设在特大地震的近场区域面临挑战。对于破裂长度达 500 公里的断层，位于断层上方的测站距离震中（破裂起始点）可能很远，但实际受到的震动极其剧烈。这种几何矛盾导致基于震源距 $R_{hyp}$ 的模型在近场表现出巨大的离散性。

Goldberg 等人通过引入**“广义平均破裂距离”**（Generalized Mean Rupture Distance, $R_p$），将 PGD 预测模型提升为符合工程标准的地面运动模型（Ground Motion Model, GMM）。$R_p$ 综合考虑了测站与断层面上所有子断层的距离，更真实地反映了能量辐射几何。  
虽然 $R_p$ 的计算需要实时的有限断层模型（Finite Fault Model），这增加了计算复杂度，但 Goldberg 等人的研究证明，为了获得高精度的近场烈度图（ShakeMap），这种复杂性是必要的。其研究给出的基于 $R_{hyp}$ 的简化形式系数依然遵循线性标度律，但为 $M_w > 8$ 的事件提供了更严格的约束 7。

## **4. 关键参数对比与数据解析**

为了直观展示各权威文献中经验公式的差异与演进，下表汇总了标准化单位后的核心回归系数。

### **表 1：全球主要文献中 PGD 震级标度律系数对比**

通用公式形式： $\log_{10}(PGD) = A + B \cdot M_w + C' \cdot \log_{10}(R)$  
(注：部分模型采用交叉项 $C \cdot M_w \cdot \log_{10}(R)$，此时距离项的实际衰减率随震级变化)

| 模型来源 (Source ID) | 年份 | 数据集特征 | A (截距) | B (震级项) | C / C' (距离项) | PGD 单位 | 备注 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **Crowell et al.** 11 | 2013 | 5 Events (JP, US, MX) | -6.687 | 1.500 | -0.214 ($C \cdot M_w$) | cm (需换算) | 早期模型，$B$ 值较高暗示小样本下的过拟合倾向。 |
| **Melgar et al.** 9 | 2015 | 10 Events (Global) | **-4.434** | **1.047** | **-0.138** (无 $M_w$) | meters | $B \approx 1$ 符合物理理论，形式简洁，适合实时计算。 |
| **Ruhl et al.** 12 | 2019 | 29 Events (Global) | **-5.919** | **1.009** | **-0.145** ($C \cdot M_w$) | meters | 权威基准。引入 $M_w$ 交叉项，表明大震衰减更慢。 |
| **Goldberg et al.** 7 | 2021 | 33 Events + Syn | -4.070 | 0.884 | 多项式复杂项 | meters | (TB18形式) 引入 $R_p$ 后系数结构变化，强调近场修正。 |
| **Fang et al.** 14 | 2020 | 22 Events (Global) | -5.025 | **0.741** | -0.111 (无 $M_w$) | m/s (PGV) | **PGV 对比：** 速度的震级系数显著小于位移，证明 PGD 对震级更敏感。 |
| **Indonesian Model** 15 | 2023 | 21 Events (Local) | -4.729 | 1.055 | -0.121 ($C \cdot M_w$) | meters | 区域模型，$C$ 值较小暗示岛弧区域衰减特征独特。 |

**数据洞察：**

1. **B 系数的稳定性：** 在 Ruhl (2019)、Melgar (2015) 和 Indonesian (2023) 模型中，震级系数 $B$ 惊人地稳定在 **1.00 - 1.05** 之间。这意味着 $M_w 每增加 1 级，PGD 振幅增加 10^1 = 10 倍。这直接印证了地震矩 $M_0$ 与位移 $D$ 的线性物理联系。  
2. **距离衰减的区域性：** 印尼模型的距离衰减系数（绝对值 0.121）略小于全球模型（0.138 - 0.145）。这可能源于印尼群岛特殊的板块碎片化结构，或者是由于该区域测站多位于震源正上方的岛屿，近场数据权重更大，导致拟合出的衰减曲线较为平缓。  
3. **PGV 与 PGD 的博弈：** Fang et al. (2020) 的数据表明，PGV 的 $B$ 系数仅为 0.741。这说明随着震级增大，地表运动速度的增长不如位移那么剧烈。虽然 PGV 在信噪比上具有优势（微分压制了低频漂移），但在分辨 $M_w 8.5$ 与 $M_w 9.0$ 的极端差异时，PGD 的动态范围更广，分辨力更强 14。

## **5. 区域异质性与构造背景的影响**

虽然全球模型提供了宏观基准，但不同构造板块的物理属性（如地壳厚度、衰减 $Q$ 值、断层类型）会导致地震波传播特征的显著差异。区域性研究揭示了这些细微却至关重要的差别。

### **5.1 印度尼西亚：岛弧环境下的特殊修正**

印度尼西亚位于多个板块的交汇处，地震活动极其频繁。与日本密集的陆地网络监测离岸俯冲带地震不同，印尼的 Mentawai 等岛屿链使得 GNSS 测站可以直接布设在震源破裂区的正上方（Up-dip）。这种特殊的“近场观测”几何结构对经验公式提出了挑战。  
研究显示，直接套用全球模型在印尼地区会产生较大的震级偏差。建立本地化的标度律（15）后，震级估算的平均绝对偏差（MAD）从全球模型的 0.3 左右降低到了 0.21。这强调了在海啸预警高风险区建立本地化参数库的必要性 15。

### **5.2 中国青藏高原：大陆内部的强震特征**

与俯冲带地震不同，中国西部的地震多发生在大陆内部的走滑断层上（如 2021 年 Maduo $M_w 7.3$ 和 2022 年 Menyuan $M_w 6.6$）。

* **Maduo 地震研究：** 针对这次发生在稀疏台网地区的高原地震，研究者不仅利用了 PGD，还详细对比了 PGV 标度律。结果发现，由于大陆地壳的低衰减特性，远场（> 500 km）的 GNSS 依然能清晰记录到长周期波形。利用 PGD 反演的震级（$M_{PGD} = 7.25$）与 USGS 目录值吻合极好，且比 PGV 结果更稳定。这证明了 GNSS 标度律在大陆内部走滑型地震中同样适用，并未表现出显著的构造依赖性偏差 2。  
* **Menyuan 地震研究：** 该案例展示了 GNSS 在“盲区”消除方面的潜力。结合强震仪和 GNSS，在震后 15 秒即可获得 $M_w 6.0$ 的可靠初值。对于震中距 200 km 内的测站，GNSS PGD 能够捕捉到强震仪积分后丢失的静态位移分量，这对于判断断层破裂方向（Directivity）至关重要 1。

### **5.3 日本 vs. 北美：数据密度与模型精度的权衡**

日本（GEONET）和北美（PBO/Network of the Americas）拥有全球最密集的 GNSS 网络。早期 Crowell (2013) 和 Fang (2014) 的研究大量基于这两地的数据。

* **一致性：** 尽管日本主导的是俯冲带逆冲型地震，而加州主导的是走滑型地震，但二者的数据混合后依然能拟合出统一的标度律。这表明在 $M_w > 7$ 的能量级别下，震源机制（Focal Mechanism）对 PGD 峰值的影响是次要的，主要控制因素依然是地震矩本身 5。  
* **3D 结构影响：** 最新的高精度模拟研究（25）指出，虽然一维经验公式表现良好，但引入日本地区的 3D 速度结构模型（考虑沉积盆地放大效应和俯冲板片的高速通道效应）可以进一步解释观测残差，特别是改善 350-400 km 距离处的位移预测精度。这意味着未来的标度律可能会引入“场地项”（Site Term）或“路径项”（Path Term）来进行二阶修正。

## **6. 技术实现细节：从原始观测到 PGD**

经验公式的准确性高度依赖于 PGD 数据本身的质量。不同的 GNSS 处理策略会引入不同特征的噪声，进而影响标度律的截距项 $A$（基准噪声水平）。

### **6.1 精密单点定位 (PPP)**

大多数全球性研究（如 Ruhl et al. 2019, Goldberg et al. 2021）采用实时 PPP 技术。

* **原理：** 利用精密卫星轨道和钟差产品，单站独立解算位置。  
* **优势：** 无论震级多大，只要测站本身不发生物理损坏，就能提供绝对参考框架下的位移，包含永久形变。  
* **挑战：** 收敛时间长（需数十分钟），且实时流极易受卫星遮挡或通信中断导致的重新初始化影响，产生虚假的大位移“跳变”。这要求在使用 PPP 数据计算 PGD 时，必须有严格的异常值剔除逻辑 19。

### **6.2 相对定位 (Relative Positioning / RTK)**

区域性研究（如 Maduo 地震中的处理）常采用相对定位 2。

* **原理：** 固定一个远场参考站，计算流动站相对于参考站的基线解。  
* **优势：** 精度极高（厘米级），消除了大部分共模误差。  
* **风险：** 在大地震中，如果“参考站”也发生了移动（例如参考站距离震中太近），会导致整个网络的位移解算错误。因此，这更适用于震后分析或小区域网络，而非广域预警。

### **6.3 变分法 (Variometric Approach)**

近年来兴起的 VADASE 或 SNIVEL 算法直接利用广播星历计算速度，再积分为位移 2。

* **优势：** 极其鲁棒，不需要外部精密改正流，完全单站自主运行。这对于预警系统的稳定性至关重要。  
* **特性：** 由于本质上是测速，它在恢复极长周期的“静态永久位移”方面略逊于 PPP，但在捕捉动态 PGD 峰值方面表现优异，且噪声水平更低，类似于一种“超长周期的宽频带地震计”。Fang et al. (2020) 的 PGV 研究主要基于此类数据 14。

## **7. 震级饱和辩论：Trugman 与 Melgar 的观点交锋**

关于 GNSS 标度律的核心价值，学术界曾展开过关于“确定性”与“饱和”的深刻辩论。

### **7.1 Trugman 的质疑：P波的局限**

Trugman et al. (2018, 2019) 通过分析大量地震数据指出，基于 P 波初动（3-4秒）特征的参数（如 $\tau_c, P_d$）在 $M_w 7.5$ 左右必然饱和。无论算法多么精妙，前几秒的物理信息不足以涵盖整个断层的破裂过程。他认为，任何声称能在数秒内确定 M8+ 地震震级的方法都违反了因果律，除非地震具有某种未知的“决定性”成核过程 3。

### **7.2 GNSS 学派的回应：演进式估算**

Melgar, Crowell 和 Ruhl 等人对此的回应是：GNSS 标度律并非试图在破裂刚开始时就“预测”最终震级，而是**实时追踪**震级随时间的演化。

* **证据：** 在 Tohoku-Oki 地震的回顾性模拟中，GNSS 算法在震后 20 秒可能仅给出 M7.5，但随着 S 波和表面波扫过更多 GNSS 台站，PGD 数值不断刷新，震级估算值在 50 秒时达到 M8.5，在 90 秒时稳定在 M9.0。  
* **结论：** GNSS 系统的优势不在于“预测未来”，而在于“如实记录”。它提供了一个不会封顶的测量仪表，只要破裂还在继续，GNSS 就能记录到更大的位移，算法输出的震级就随之攀升。这种**非饱和特性**是其相对于惯性仪器的决定性优势 1。

## **8. 应用与展望：融入多灾种预警体系**

### **8.1 现有系统的集成**

目前，美国西海岸的 ShakeAlert 系统已正式集成了名为 **G-FAST** (Geodetic First Approximation of Size and Time) 的模块。该模块运行 Crowell et al. (2016) 的算法，作为地震计算法的补充。

* **融合策略：** 系统设定了逻辑门（Logic Gates）。仅当传统的地震计算法检测到 $M_w > 6.0$ 的潜在事件时，才激活 GNSS 模块。这是为了防止 GNSS 高噪声基底引发虚警。一旦激活，若 GNSS 给出更高的震级估算，系统将采信 GNSS 结果以避免大震饱和 19。

### **8.2 下一代技术方向**

1. **机器学习的介入：** 研究人员正尝试使用卷积神经网络（CNN）和循环神经网络（RNN）直接处理 GNSS 波形。初步结果显示，深度学习模型能比传统经验公式更早地提取出大震特征，甚至在 PGD 尚未达到峰值时预测其趋势，均方根误差（RMSE）可低至 0.4 级 23。  
2. **实时有限断层反演：** 随着算力的提升，未来的方向是利用 GNSS 密集的空间采样，不仅估算震级，还实时反演断层的滑动分布（Slip Distribution）。这将直接生成地表变形图，为海啸预警提供比单一震级参数更具决定性的初始场信息 7。

## **结语**

综上所述，关于地震矩震级与 GNSS 振幅及距离关系的经验公式研究，已经从早期的探索性实验发展为具备全球通用标准和区域精细化修正的成熟体系。以 $\log_{10}(PGD) = A + 1.0 \cdot M_w - 0.14 \cdot \log_{10}(R)$ 为代表的物理模型，成功地将大地测量学手段引入了地震速报领域，填补了传统地震学在特大地震监测中的盲区。这一跨学科的融合，不仅加深了我们对地震破裂过程物理机制的理解，更为构建更具韧性的全球防灾减灾体系提供了坚实的技术支撑。

#### **Works cited**

1. Earthquake magnitude scaling using seismogeodetic data | Request PDF - ResearchGate, accessed December 24, 2025, [https://www.researchgate.net/publication/259534083_Earthquake_magnitude_scaling_using_seismogeodetic_data](https://www.researchgate.net/publication/259534083_Earthquake_magnitude_scaling_using_seismogeodetic_data)  
2. Earthquake Magnitude Estimation from High-Rate GNSS Data: A Case Study of the 2021 Mw 7.3 Maduo Earthquake - MDPI, accessed December 24, 2025, [https://www.mdpi.com/2072-4292/13/21/4478](https://www.mdpi.com/2072-4292/13/21/4478)  
3. Peak ground displacement saturates exactly when expected: Implications for earthquake early warning - USGS Publications Warehouse, accessed December 24, 2025, [https://pubs.usgs.gov/publication/70203402](https://pubs.usgs.gov/publication/70203402)  
4. Magnitude M versus log peak displacement log10Pd and comparison to the... - ResearchGate, accessed December 24, 2025, [https://www.researchgate.net/figure/Magnitude-M-versus-log-peak-displacement-log10Pd-and-comparison-to-the-likelihood_fig5_332451477](https://www.researchgate.net/figure/Magnitude-M-versus-log-peak-displacement-log10Pd-and-comparison-to-the-likelihood_fig5_332451477)  
5. Earthquake magnitude calculation without saturation from the scaling of peak ground displacement - Richard Allen, accessed December 24, 2025, [https://rallen.berkeley.edu/pub/2015melgarb/Melgar-EtAl-PGDscaling-GRL-2015.pdf](https://rallen.berkeley.edu/pub/2015melgarb/Melgar-EtAl-PGDscaling-GRL-2015.pdf)  
6. Earthquake magnitude scaling using seismogeodetic data - AKShield, accessed December 24, 2025, [http://akshield.pbworks.com/w/file/fetch/77669264/crowell_2013_scaling.pdf](http://akshield.pbworks.com/w/file/fetch/77669264/crowell_2013_scaling.pdf)  
7. A Ground-Motion Model for GNSS Peak Ground Displacement, accessed December 24, 2025, [https://pages.uoregon.edu/vjs/files/Goldberg_etal2021.pdf](https://pages.uoregon.edu/vjs/files/Goldberg_etal2021.pdf)  
8. Determination of earthquake magnitude using GPS displacement waveforms from real-time precise point positioning - Oxford Academic, accessed December 24, 2025, [https://academic.oup.com/gji/article/196/1/461/589024](https://academic.oup.com/gji/article/196/1/461/589024)  
9. Earthquake magnitude calculation without saturation from the scaling of peak ground displacement: GPS PGD SCALING - ResearchGate, accessed December 24, 2025, [https://www.researchgate.net/publication/278637904_Earthquake_magnitude_calculation_without_saturation_from_the_scaling_of_peak_ground_displacement_GPS_PGD_SCALING](https://www.researchgate.net/publication/278637904_Earthquake_magnitude_calculation_without_saturation_from_the_scaling_of_peak_ground_displacement_GPS_PGD_SCALING)  
10. Incorporating real-time GNSS-based earthquake early warning in the ShakeAlert system, accessed December 24, 2025, [https://cais.gsi.go.jp/UJNR/14th/doc/abst/O-28.pdf](https://cais.gsi.go.jp/UJNR/14th/doc/abst/O-28.pdf)  
11. A Global Database of Strong-Motion Displacement GNSS Recordings and an Example Application to PGD Scaling - Richard Allen, accessed December 24, 2025, [https://rallen.berkeley.edu/pub/2019ruhl/RuhlEtAl-GlobalGNSSdatabase-PGDscaling-SRL-2019.pdf](https://rallen.berkeley.edu/pub/2019ruhl/RuhlEtAl-GlobalGNSSdatabase-PGDscaling-SRL-2019.pdf)  
12. A Global Database of Strong‐Motion Displacement GNSS Recordings and an Example Application to PGD Scaling - ResearchGate, accessed December 24, 2025, [https://www.researchgate.net/publication/328684867_A_Global_Database_of_Strong-Motion_Displacement_GNSS_Recordings_and_an_Example_Application_to_PGD_Scaling](https://www.researchgate.net/publication/328684867_A_Global_Database_of_Strong-Motion_Displacement_GNSS_Recordings_and_an_Example_Application_to_PGD_Scaling)  
13. A ground motion model for GNSS peak ground displacement - USGS Publications Warehouse, accessed December 24, 2025, [https://pubs.usgs.gov/publication/70230324](https://pubs.usgs.gov/publication/70230324)  
14. Earthquake Magnitude Scaling Using Peak Ground Velocity Derived from High-Rate GNSS Observations - ResearchGate, accessed December 24, 2025, [https://www.researchgate.net/publication/346344159_Earthquake_Magnitude_Scaling_Using_Peak_Ground_Velocity_Derived_from_High-Rate_GNSS_Observations](https://www.researchgate.net/publication/346344159_Earthquake_Magnitude_Scaling_Using_Peak_Ground_Velocity_Derived_from_High-Rate_GNSS_Observations)  
15. Robust Estimation of Earthquake Magnitude in Indonesia Using PGD Scaling Law from Regional High-Rate GNSS Data - PubMed Central, accessed December 24, 2025, [https://pmc.ncbi.nlm.nih.gov/articles/PMC12252110/](https://pmc.ncbi.nlm.nih.gov/articles/PMC12252110/)  
16. Comparison of several PGD scaling law coefficients. - ResearchGate, accessed December 24, 2025, [https://www.researchgate.net/figure/Comparison-of-several-PGD-scaling-law-coefficients_tbl3_393262976](https://www.researchgate.net/figure/Comparison-of-several-PGD-scaling-law-coefficients_tbl3_393262976)  
17. Rapid estimation of source parameters for the 2022 Mw 6.6 Menyuan earthquake with combined high-rate GNSS and strong motion data, accessed December 24, 2025, [https://d-nb.info/1358288372/34](https://d-nb.info/1358288372/34)  
18. Real-Time High-Rate GNSS Displacements: Performance Demonstration During the 2019 Ridgecrest, CA Earthquakes - EarthArXiv, accessed December 24, 2025, [https://eartharxiv.org/repository/object/733/download/1611/](https://eartharxiv.org/repository/object/733/download/1611/)  
19. Incorporation of real-time earthquake magnitudes estimated via peak ground displacement scaling in the ShakeAlert Earthquake Early Warning system - USGS.gov, accessed December 24, 2025, [https://www.usgs.gov/publications/incorporation-real-time-earthquake-magnitudes-estimated-peak-ground-displacement](https://www.usgs.gov/publications/incorporation-real-time-earthquake-magnitudes-estimated-peak-ground-displacement)  
20. High-rate GNSS Observations and Finite Fault Models of Moderate to Large Earthquakes | USGS Science Data Catalog, accessed December 24, 2025, [https://data.usgs.gov/datacatalog/data/USGS:60ca3d3bd34e86b938a10659](https://data.usgs.gov/datacatalog/data/USGS:60ca3d3bd34e86b938a10659)  
21. View of Validation of Peak Ground Velocities Recorded on Very-high rate GNSS Against NGA-West2 Ground Motion Models - Seismica, accessed December 24, 2025, [https://seismica.library.mcgill.ca/article/view/239/405](https://seismica.library.mcgill.ca/article/view/239/405)  
22. Geodetic Observations of Weak Determinism in Rupture Evolution of Large Earthquakes - University of California, Berkeley, accessed December 24, 2025, [https://rallen.berkeley.edu/pub/2018goldberg/GoldbergEtAl-WeakDeterminism-GNSS-Japan-JGR-2018.pdf](https://rallen.berkeley.edu/pub/2018goldberg/GoldbergEtAl-WeakDeterminism-GNSS-Japan-JGR-2018.pdf)  
23. Simultaneous magnitude and slip distribution characterization from high-rate GNSS using deep learning - Oxford Academic, accessed December 24, 2025, [https://academic.oup.com/gji/article-pdf/238/1/91/57465577/ggae140.pdf](https://academic.oup.com/gji/article-pdf/238/1/91/57465577/ggae140.pdf)  
24. Time evolution of log peak displacement log10Pd for different magnitude... - ResearchGate, accessed December 24, 2025, [https://www.researchgate.net/figure/Time-evolution-of-log-peak-displacement-log10Pd-for-different-magnitude-earthquakes_fig3_332451477](https://www.researchgate.net/figure/Time-evolution-of-log-peak-displacement-log10Pd-for-different-magnitude-earthquakes_fig3_332451477)
