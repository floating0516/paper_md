# A Hybrid Deep Learning Model for Rapid Probabilistic Earthquake Source Parameter Estimation With Displacement Waveforms From a Flexible Set of Seismic or HR-GNSS Stations

Xuekai Lin [,](https://orcid.org/0000-0001-8866-6592) Caijun Xu [,](https://orcid.org/0000-0002-3459-7824) Guoyan Jiang, and Jianfei Zang

*Abstract*— The prompt and reliable determination of seismic source parameters, which provide information on earthquake location (LOC), magnitude (MAG), and focal mechanism (FM), is an imperative undertaking after a destructive earthquake. Deep learning (DL) techniques, owing to their excellent ability to extract pertinent features from waveforms, have gained growing popularity in addressing the challenge of rapid seismic source characterization. However, most existing DL models, particularly those for FM estimation, rely on a fixed configuration of stations. In this work, we propose a hybrid DL model tailored to probabilistic seismic source characterization using displacement waveforms from a flexible set of seismic or high rate Global Navigation Satellite System (HR-GNSS) stations. The proposed model encompasses a convolutional neural network (CNN) module, a graph module, and a mixture density network (MDN) module. Preliminary features are first extracted by the CNN module for each station. The graph module, where a graph attention network (GAT) branch and a maximum aggregation branch are included, then aggregates these features, enabling the adaptive learning of edge information among stations. The MDN module finally calculates the posterior probability distribution of each source parameter. The proposed model performed best compared to benchmark models within synthetic test datasets. The established model was then applied to estimate the source parameters of five events with *M* > 5 in the 2019 Ridgecrest earthquake sequence and three other representative earthquakes worldwide. Probabilistic estimates that are consistent with known published ground-truth values could be obtained within seconds, verifying the effectiveness and efficiency of the proposed hybrid model in real-world scenarios.

Manuscript received 3 April 2023; revised 15 September 2023; accepted 17 October 2023. Date of publication 28 November 2023; date of current version 5 December 2023. This work was supported by the National Natural Science Foundation of China under Grant 42130101, Grant 41721003, and Grant 42074007. *(Corresponding author: Caijun Xu.)*

Xuekai Lin is with the School of Geodesy and Geomatics, Wuhan University, Wuhan 430079, China (e-mail: xklin@whu.edu.cn).

Caijun Xu is with the School of Geodesy and Geomatics, Wuhan University, Wuhan 430079, China, also with the Hubei Luojia Laboratory, Wuhan 430079, China, and also with the Key Laboratory of Geospace Environment and Geodesy, Ministry of Education, Wuhan University, Wuhan 430079, China (e-mail: cjxu@sgg.whu.edu.cn).

Guoyan Jiang is with the School of Geodesy and Geomatics, Wuhan University, Wuhan 430079, China, and also with the Hubei Luojia Laboratory, Wuhan 430079, China (e-mail: gyjiang@whu.edu.cn).

Jianfei Zang is with the College of Oceanography and Space Informatics, China University of Petroleum (East China), Qingdao 266580, China (e-mail: jianfeizang@upc.edu.cn).

This article has supplementary downloadable material available at https://doi.org/10.1109/TGRS.2023.3334729, provided by the authors.

Digital Object Identifier 10.1109/TGRS.2023.3334729

*Index Terms*— Deep learning (DL), earthquake source observations, high-rate Global Navigation Satellite System (HR–GNSS), probabilistic inversion, seismology.

#### <span id="page-0-4"></span><span id="page-0-3"></span><span id="page-0-0"></span>I. INTRODUCTION

R APID and accurate determination of earthquake source parameters, including the hypocenter location (LOC), magnitude (MAG), and focal mechanism (FM), is a foundational task in earthquake seismology. These parameters of an earthquake not only provide valuable insights into the physics of the earthquake but reveal potential damage caused by this event. With the timely availability of these source parameters, more reliable ground motion estimates can be aimed [\[1\], wh](#page-14-0)ich is of particular relevance in earthquake and tsunami early warning, emergency response, and postearthquake rescue. Additionally, in-depth investigations of the rupture process [\[2\],](#page-14-1) [3] [and](#page-14-2) the mechanism of earthquake occurrence [\[4\],](#page-14-3) [\[5\],](#page-14-4) prediction of the aftershock trend [\[6\], an](#page-14-5)d analysis of regional tectonics and stress state [\[7\]](#page-14-6) also require these parameters to inform the fault geometry or serve as a reference model.

<span id="page-0-13"></span><span id="page-0-12"></span><span id="page-0-11"></span><span id="page-0-10"></span><span id="page-0-9"></span><span id="page-0-8"></span><span id="page-0-7"></span><span id="page-0-6"></span><span id="page-0-5"></span><span id="page-0-2"></span><span id="page-0-1"></span>Seismic source parameter estimation has long been approached as an inverse problem using various inversion algorithms. Typically, the LOC of earthquakes is determined using travel time-based methods, which encompass a multistep process of seismic phase picking, phase association, and localization [\[8\]. P-](#page-14-7)wave polarities [\[9\], an](#page-14-8)d S/P amplitude ratios [\[10\]](#page-14-9) are commonly used to determine earthquake FMs. Seismic waveforms carry more information about the seismic source, the utilization of which can relax the number of required stations for both earthquake LOC [\[11\]](#page-14-10) and FM [\[12\],](#page-14-11) [\[13\]](#page-14-12) determination. However, conventional inversion algorithms only provide a best-fit solution without a comprehensive uncertainty analysis. To address this issue, it is more desirable to use Bayesian frameworks, such as the Markov chain Monte Carlo (McMC) algorithm, that estimate the posterior probability distribution over the whole model parameter space [\[14\].](#page-14-13) Nevertheless, Bayesian methods are computationally intensive and time-consuming due to the need to generate sufficient samples by forward modeling, making them unsuitable for situations with stringent real-time requirements. Moreover, whether probabilistic or not, most traditional inversion methods require manual intervention and cannot be fully automated.

1558-0644 © 2023 IEEE. Personal use is permitted, but republication/redistribution requires IEEE permission. See https://www.ieee.org/publications/rights/index.html for more information.

<span id="page-1-22"></span><span id="page-1-21"></span><span id="page-1-20"></span><span id="page-1-19"></span><span id="page-1-14"></span><span id="page-1-13"></span><span id="page-1-12"></span><span id="page-1-11"></span><span id="page-1-10"></span><span id="page-1-9"></span><span id="page-1-8"></span><span id="page-1-7"></span><span id="page-1-6"></span><span id="page-1-5"></span><span id="page-1-2"></span>Recent advancements in deep learning (DL) have shown great promise in improving the accuracy, speed, and automation of a wide spectrum of earthquake monitoring tasks [\[15\],](#page-14-14) [\[16\], i](#page-14-15)ncluding earthquake detection [\[17\],](#page-14-16) [\[18\], p](#page-14-17)hase picking [\[19\],](#page-14-18) [\[20\],](#page-14-19) [\[21\],](#page-14-20) [\[22\], a](#page-14-21)nd seismic source parameter (e.g., LOC [\[23\],](#page-14-22) [\[24\],](#page-14-23) [\[25\],](#page-14-24) [\[26\],](#page-14-25) [\[27\],](#page-14-26) [\[28\],](#page-14-27) [\[29\],](#page-14-28) [\[30\],](#page-14-29) [\[31\], M](#page-14-30)AG [\[32\],](#page-14-31) [\[33\],](#page-15-0) [\[34\], a](#page-15-1)nd FM [\[35\],](#page-15-2) [\[36\],](#page-15-3) [\[37\]\) e](#page-15-4)stimation, among others. The capability of a well-trained DL model to automatically extract features from seismic waveforms and learn complex nonlinear relationships between inputs and outputs has made it well-suited for the rapid characterization of earthquake sources. However, most existing DL models for earthquake source parameter estimation rely on fixed station inputs, limiting their applicability in real-time scenarios with variable stations. A few exceptions [\[26\],](#page-14-25) [\[30\],](#page-14-29) [\[31\]](#page-14-30) can only tackle the problem of earthquake LOC and MAG estimation, with FM yet to be addressed.

This article presents a hybrid DL model designed to produce posterior PDFs of earthquake source parameters using displacement waveforms recorded by a variable set of broadband seismometers or high-rate Global Navigation Satellite System (HR-GNSS) stations, which has not been achieved for earthquake FM determination. The proposed model seamlessly integrates three core modules, namely, a convolutional neural network (CNN) module, a graph module, and a mixture density network (MDN) module. The CNN module is responsible for extracting relevant features from the displacement time series of each station. The graph module, featuring a graph attention network (GAT) branch and a simple maximum aggregation branch, is designed to combine the extracted features and capture the spatial dependencies among stations by paying more attention to stations and edges with more relevant information. The graph module is the key to making the output independent of the station order and reducing the model's sensitivity to the number of available stations. The MDN module enables probabilistic prediction and realistic uncertainty evaluation while capturing the nonunique nature present in the FM parameters. To evaluate the effectiveness of the proposed model, we compared it with benchmark models using synthetic test datasets. Furthermore, we applied the trained model to determine the source parameters of five events with *M* > 5 in the 2019 Ridgecrest earthquake sequence, as well as three other representative earthquakes from diverse regions, to demonstrate its efficacy in real-world scenarios.

The rest of this article is structured as follows. In Section [II,](#page-1-0) we provide a comprehensive review of pertinent literature on DL-based seismic source parameter estimation. Section [III](#page-2-0) describes the source parameters to be solved, the generation of synthetic data, and the details of the proposed hybrid model. Section [IV](#page-6-0) provides an extensive evaluation of the proposed hybrid model and furnishes numerical comparisons with benchmark models using synthetic test data. The applicability of our hybrid model in real-world scenarios is demonstrated in Section [V](#page-10-0) using field data. We present some discussions in Section [VI,](#page-12-0) and our study concludes with Section [VII.](#page-14-32)

### <span id="page-1-26"></span><span id="page-1-25"></span><span id="page-1-24"></span>II. RELATED WORK

<span id="page-1-0"></span>Prior to the outbreak of modern DL techniques, Käufl et al. [\[38\],](#page-15-5) [\[39\],](#page-15-6) [\[40\]](#page-15-7) employed fully connected MDN for estimating point source parameters with multistation Authorized licensed use limited to: Southern University of Science and Technology. Downloaded on June 18,2025 at 08:50:57 UTC from IEEE Xplore. Restrictions apply.

<span id="page-1-27"></span><span id="page-1-23"></span><span id="page-1-18"></span><span id="page-1-17"></span><span id="page-1-16"></span><span id="page-1-15"></span><span id="page-1-4"></span><span id="page-1-3"></span><span id="page-1-1"></span>observations of the static coseismic offset, dynamic displacement waveforms recorded by HR-GNSS, or strong motion data. MDN ensembles were found to provide conservative uncertainty estimates and serve as alternatives to traditional McMC sampling [\[41\].](#page-15-8) However, the fully connected structure employed in these studies had limited feature extraction capability due to excessive network parameters, resulting in indeterminate hypocenter depths and large uncertainties for some other parameters. Some studies have used extracted arrival times of seismic phases as inputs rather than full waveforms to conduct seismic source localization [\[42\], w](#page-15-9)hich can alleviate this issue to some extent.

<span id="page-1-28"></span>Contemporary DL models for seismic source parameter estimation typically involve convolutional layers to work with waveform data, leading to improved estimation results. Upon the data used, these DL-based seismic source parameter estimation approaches can be classified into single-station methods and multistation methods. Single-station DL approaches have been successfully applied to estimate earthquake LOC [\[23\],](#page-14-22) [\[27\]](#page-14-26) and MAG [\[32\],](#page-14-31) [\[34\]. H](#page-15-1)owever, due to the inadequate data coverage, the performance of single-station approaches is limited and they cannot be used to determine FMs. In contrast, multistation CNNs have demonstrated the ability to improve the accuracy of LOC [\[24\],](#page-14-23) [\[25\]](#page-14-24) and MAG [\[28\],](#page-14-27) [\[33\]](#page-15-0) estimation. One of the key challenges of multistation approaches is the scarcity of real-world data with manually annotated parameters as labels since all recordings from multiple stations during an earthquake only provide one training sample. To mitigate this constraint, multistation DL models trained with synthetic data have been used to determine earthquake LOC [\[29\]](#page-14-28) and FMs [\[35\],](#page-15-2) [\[36\],](#page-15-3) [\[37\]. F](#page-15-4)or instance, the FMNet, a fully convolutional network, was proposed in [\[35\]](#page-15-2) for realtime FM determination. In [\[37\], a](#page-15-4) multibranch DL approach was presented to determine both the full moment tensor and the LOC of microseismic sources.

<span id="page-1-30"></span><span id="page-1-29"></span>Multistation models utilizing standard convolutional layers tend to memorize the specific pattern of station configuration during training. Therefore, the number and arrangement of stations during the inference stage must be consistent with those employed during training, which is not always the case in reality particularly when factors such as disabled or newly installed stations are taken into account. Additionally, conventional CNNs are designed to work with evenly spaced data, which is unsuitable for multistation seismic source parameter estimation, as the "adjacent" stations in the data may be extraneous in space. To address these challenges, some DL models that incorporate a graph module [\[43\]](#page-15-10) have been employed. By treating each seismic station as a node in a graph, van den Ende and Ampuero [\[26\]](#page-14-25) proposed a graph neural network (GNN) that aggregates the feature vectors extracted from multiple stations through a simple max aggregator to estimate earthquake LOC and MAG. Costantino et al. [\[44\]](#page-15-11) employed a similar GNN architecture to accommodate daily GNSS position time series for LOC and MAG estimation. They also harnessed standard 2-D CNNs and time seriesbased transformer to extract spatial–temporal information from deformation fields represented in the form of image and image time series, respectively. However, the GNN with a simple max aggregator does not involve the exchange of information among stations and may not capture their complex

<span id="page-2-1"></span>TABLE I
SUMMARY OF SELECTED WORKS ON DL-BASED SEISMIC SOURCE
PARAMETER ESTIMATION WITH MULTISTATION WAVEFORMS

| 4       | Source    | Parame       | ters      |           |                               |                                |
|---------|-----------|--------------|-----------|-----------|-------------------------------|--------------------------------|
| Work    | LOC       | MAG          | FM        | CNN       | Graph Module                  | Probabilistic Module           |
| [38-40] | $\sqrt{}$ | $\sqrt{}$    | $\sqrt{}$ | ×         |                               | √(MDN)                         |
| [24]    | $\sqrt{}$ |              |           | $\sqrt{}$ |                               |                                |
| [25]    | $\sqrt{}$ |              |           | $\sqrt{}$ |                               | $\sqrt{\text{(assigned PDF)}}$ |
| [28]    | $\sqrt{}$ | $\sqrt{}$    |           | $\sqrt{}$ |                               | $\sqrt{\text{(assigned PDF)}}$ |
| [33]    |           | $\checkmark$ |           | $\sqrt{}$ |                               | $\sqrt{\text{(assigned PDF)}}$ |
| [35]    |           |              | $\sqrt{}$ | $\sqrt{}$ |                               | $\sqrt{\text{(assigned PDF)}}$ |
| [26]    | $\sqrt{}$ | $\sqrt{}$    |           | $\sqrt{}$ | $\sqrt{\text{(max-aggre)}}$   | $\sqrt{\text{(MC dropout)}}$   |
| [29]    | $\sqrt{}$ | $\sqrt{}$    |           | $\sqrt{}$ |                               |                                |
| [30]    | $\sqrt{}$ | $\sqrt{}$    |           | $\sqrt{}$ | $\sqrt{\text{(transformer)}}$ | √(MDN)                         |
| [31]    | $\sqrt{}$ | $\sqrt{}$    |           | $\sqrt{}$ | √(dynamic GCN)                |                                |
| [36]    |           |              | $\sqrt{}$ | $\sqrt{}$ |                               | √(BNNs)                        |
| [37]    | $\sqrt{}$ | $\sqrt{}$    | $\sqrt{}$ | $\sqrt{}$ |                               | √(MC dropout)                  |
| This    | ,         | ,            | ,         | ,         | 1.0.1                         | la man                         |
| study   | √         | ٧            | √         | √         | √(GAT)                        | √(MDN)                         |

spatial dependencies. Münchmeyer et al. [30] introduced an attention-based transformer to replace the max aggregator. More recently, Zhang et al. [31] presented a spatiotemporal graph convolutional network (GCN) for more accurate earthquake LOC and MAG estimation, where the adjacent matrix of the graph is dynamically constructed. Despite the effectiveness of these graph-based models in estimating earthquake LOC and MAG, their performance for earthquake FM parameters has yet to be investigated.

<span id="page-2-3"></span>In addition, it is crucial for DL-based seismic source parameter estimation systems to represent uncertainty in a trustworthy manner so as to evaluate the reliability of the estimation [16], [45], particularly in consideration of the potential multimodal nature of FM parameters. In [25], [28], and [35], artificially assigned Gaussian probability distributions are used as the training labels, resulting in unrealistic uncertainty estimates. Monte Carlo (MC) dropout [26], [37] and BNNs [27], [36] have emerged as popular techniques for quantifying uncertainty in DL seismology by producing variable outputs through the alteration of network connections and weights, respectively. Despite their effectiveness, both techniques require the forward calculation to be repeated thousands of times, leading to an increase in response time. Instead, MDN directly outputs learnable parameters of the approximated PDF and provides a more efficient means of achieving probabilistic estimation [30], [41].

Table I summarizes some selected studies in the field of DL-based seismic source characterization using multistation waveforms, specifically highlighting the source parameters addressed and the techniques employed to implement graph learning and probabilistic estimation.

#### III. METHODOLOGY

#### <span id="page-2-0"></span>A. Problem Statement

Consider a network comprising  $N_r$  monitoring stations, each of which records three-component waveforms  $\mathbf{x}_i \in \mathbb{R}^{T \times 3}$ 

 $(i=1,2,\ldots,N_r)$  with T timestamps. Collectively, the waveforms from all stations constitute a third-order tensor, denoted as  $\mathbf{X} \in \mathbb{R}^{N_r \times T \times 3}$ . Let  $\mathbf{m} = [m_1, m_2, \ldots, m_P]^T \in \mathbb{R}^P$ , a vector of size P, be the source parameters to be estimated, with each element  $m_p$  representing a single source parameter. P is the number of source parameters. The form of  $m_p$  and the value of P depend on the specific parameterization of the earthquake source model. Estimating  $\mathbf{m}$  based on  $\mathbf{X}$  is a typical inverse problem in geophysics. Different from the forward modeling that calculates measurements  $\mathbf{X}$ , given a set of preassigned model parameters  $\mathbf{m}$  through a deterministic forward operator  $\mathbf{X} = g(\mathbf{m})$ , the inverse problem is usually nondeterministic and has nonunique solutions, meaning that it is challenging to formulate the inverse mapping  $\mathbf{m} = g^{-1}(\mathbf{X})$  explicitly.

From a probabilistic perspective, the complete solution to the inverse problem can be found by determining the posterior distribution of  $\mathbf{m}$  conditioned on  $\mathbf{X}$ , which, according to Bayes' theorem, can be expressed as follows:

$$p(\mathbf{m}|\mathbf{X}) = p(\mathbf{X}, \mathbf{m}) / p(\mathbf{X}) = cp(\mathbf{m})p(\mathbf{X}|\mathbf{m}).$$
(1)

Here, both  $\mathbf{m}$  and  $\mathbf{X}$  are treated as random variables. The prior PDF p ( $\mathbf{m}$ ) represents our prior knowledge of the source parameters, while the conditional PDFs  $p(\mathbf{m}|\mathbf{X})$  and  $p(\mathbf{X}|\mathbf{m})$  denote the posterior PDF of  $\mathbf{m}$  and data likelihood, respectively. The likelihood of the observed data  $p(\mathbf{X})$  is the Bayesian evidence and serves as a normalization factor. The primary goal of this study is to establish a DL model to learn the function  $f_{\mathbf{W}}(\mathbf{X}) = p(\mathbf{m}_p|\mathbf{X})$ , where  $\mathbf{W}$  denotes the set of all the trainable parameters in the DL model, to approximate the probabilistic inverse mapping. Additionally, we require this function to be permutation invariant with respect to the order of stations in  $\mathbf{X}$  and less sensitive to the number of available stations, such that the model can effectively operate in scenarios with varying sets of stations.

#### <span id="page-2-2"></span>B. Source Parameterization and Data Preparation

DL is a typical data-driven technique that involves extensive trainable parameters necessitating tuning with a substantial dataset. However, the number of real-world earthquake events with manually determined source parameters, especially FMs, is commonly inadequate within a specific region, even in those with high seismicity. Therefore, we use synthetic rather than real-world datasets to train our DL model.

The adoption of synthetic data does not impair the model's validity but rather addresses issues that cannot be handled using real-world data. The ground truths of realistic samples are typically ascertained manually through classical inversion algorithms, which are commonly based on the agreement between the synthetic and observed waveforms. This implies that the ground-truth values of real-world data also carry uncertainties stemming from inaccuracies in forward modeling. Consequently, it is reasonable to infer that models trained on synthetic data can attain a level of validity on par with those trained on real-world datasets. Moreover, training on synthetic data extends the applicability of our framework to regions with limited historical seismicity but a potential for seismic hazards. Meanwhile, synthetic samples contribute to the creation of a diverse and representative training dataset that spans a

broader range of potential earthquake scenarios. Furthermore, synthetic events circumvent the issue of unbalanced magnitude distributions present in real-world earthquakes revealed by the Gutenberg–Richter law. The presence of such an imbalanced distribution often poses challenges in achieving robust model training.

In this study, we constrain ourselves to the double-couple (DC) source, which is equivalent to pure shear dislocation on a planar fault. The DC source is adequate to explain the radiation patterns generated by most tectonic earthquakes, and the corresponding parameters are easier to interpret. Furthermore, this choice allows for a reduction in the dimensionality of the model space, which simplifies the inversion procedure and thus is advantageous in real-time scenarios. The FM parameters, which are the strike  $\kappa$ , dip  $\delta$ , and rake  $\sigma$ , along with the magnitude of the slip vector, define a basic pure shear faulting. The former two parameters determine the geometry of the fault plane and the rake angle designates the faulting style. The magnitude of the slip vector, associated with the scalar seismic moment  $M_0$ , is often replaced with the moment magnitude (Mw) of the earthquake. Together with the centroid LOC (latitude  $\varphi$ , longitude  $\lambda$ , and depth h), these four parameters  $(\kappa, \delta, \sigma, \text{ and Mw})$  provide a complete description for any DC

We utilize the open-source toolbox Pyrocko [46] to handle the calculation and storage of green functions (GFs) and perform the synthetic waveform simulation. The GFs are precalculated with the QSEIS backend [47] which implements a reflectivity method based on an orthonormal propagator algorithm and is suitable for modeling seismograms in a 1-D stratified half-space. A triangular source time function is assumed for each DC source, with a half duration related to  $M_0$  as follows:

$$\tau = a \cdot 10^{-8} M_0^{1/3} \tag{2}$$

where a is a scale factor and usually takes an empirical value of 1.05.

For a specific parameter vector  $\mathbf{m}$ , the corresponding three-component displacement waveforms at target stations are generated by evaluating the forward operator  $\mathbf{X} = g(\mathbf{m})$  with a sampling rate of 1 Hz. For each synthetic event, the waveforms from all stations are aligned to the origin time of this event, and we select the window containing 128-s data to train the DL model. As in [39], we apply a preprocessing step where the original N-E-Z waveforms  $[u_N(t), u_E(t), u_Z(t)]$  are transformed into a logarithmic quantity  $[u_1(t)]$  and two angular quantities  $[u_2(t), u_3(t)]$  as follows:

$$u_1(t) = \log_{10} \sqrt{(u_N(t))^2 + (u_E(t))^2 + (u_Z(t))^2}$$
 (3)

$$u_2(t) = \arccos\left(u_N(t)/u_1(t)\right) \tag{4}$$

<span id="page-3-3"></span>
$$u_3(t) = \arctan 2(u_F(t), u_Z(t)).$$
 (5)

Such preprocessing preserves amplitude information crucial for MAG estimation in the original waveforms while improving the stability and efficiency of model training.

The method presented in [48] is adopted to add synthetic noise to the simulated waveforms. The method comprises four steps: first, a time series of Gaussian white noise with a specified sampling rate (1 Hz in our case) and duration is

<span id="page-3-4"></span>generated. Then, the white noise time series is transformed to the frequency domain through the Fourier transform, retaining the randomized phase spectrum. In the frequency domain, the power spectral density (PSD) is substituted with that of a reference noise model. Lastly, the synthetic noise time series is reconstructed by performing the inverse Fourier transform. We construct replacement reference PSDs through linear interpolation based on the new high noise model (NHNM) and new low noise model (NLNM) of Peterson [49]. We randomly generate the interpolated quantile points following the Gaussian distribution with a mean of 50% and a standard deviation of 20% to simulate scenarios with different SNRs. Adding synthetic noise plays a role similar to Tikhonov regularization and helps to improve the model's generalizability. Additionally, we introduced a random time shift of up to 2 s to each synthetic seismogram.

#### C. Topology of the Proposed Model

<span id="page-3-1"></span>We employ a hybrid architecture to construct an end-to-end probabilistic DL model that decomposes the input waveforms from a flexible set of stations into relevant feature maps and finally generates the marginal PDF for each of the seven parameters of a DC source. A schematic illustration of the topology and workflow of the constructed model is presented in Fig. 1. The transformed waveforms  $\mathbf{X} \in \mathbb{R}^{N_r \times T \times 3}$ , together with the station coordinates  $\mathbf{S} \in \mathbb{R}^{N_r \times 3}$ , constitute the external input of the proposed hybrid network, where the timestamps T is fixed to 128 in accordance with our setting (128-s waveforms after the earthquake with 1-Hz sampling rate). Each row of  $\mathbf{S}$  denotes the longitude, latitude, and elevation of one station and these values are normalized between -1 and 1 based on the predefined minimum and maximum values for each component.

<span id="page-3-2"></span><span id="page-3-0"></span>In addition to the input section, the main body of our designed DL model integrates three basic modules that are connected in sequence: a CNN encoder that serves as a feature extractor for time-series recordings, a two-path graph module that combines features extracted by multiple stations, and a two-layer fully connected MDN that calculates probabilistic estimates for each source parameter (Fig. 1). The details of these three modules are elaborated below and the implementation details can be found in Supplementary Table S1.

1) CNN Module: As shown in Fig. 1, the transformed waveforms first undergo processing through a CNN encoder composed of seven convolutional blocks, each consisting of a convolutional layer, a pooling layer, and a leaky rectified linear unit (ReLU) activation function. The convolutional layer performs 1-D convolution on each three-component recording of a station along the temporal dimension. Given an input matrix  $\mathbf{E} \in \mathbb{R}^{N_r \times T' \times C_E}$  with T' time stamps and  $C_E$  channels, the 1-D convolution in our model is defined as follows:

$$\mathbf{F}_{i} = (\mathbf{E} * \mathbf{K}_{i}) + b_{i} (i = 1, 2, \dots, C_{F})$$
 (6)

where  $\mathbf{K}_i \in \mathbb{R}^{1 \times k \times C_E}$  and  $b_i \in \mathbb{R}$  are the *i*th learnable 1-D convolution kernel with a length of *k* and the scalar bias, respectively. Here, \* represents the convolution operator that applies the kernel  $\mathbf{K}_i$  to each possible offset of the input matrix  $\mathbf{E}$  in the temporal dimension. The output feature map corresponding to the *i*th kernel is denoted as  $\mathbf{F}_i \in \mathbb{R}^{N_r \times T'}$ .

<span id="page-4-0"></span>![](_page_4_Figure_2.jpeg)

Fig. 1. Schematic of the overall structure of the proposed hybrid DL model. The colored block in the graph module indicates the position where the maximum value of the corresponding component is located.

More specifically, let  $\mathbf{e}_j \in \mathbb{R}^{T' \times C_E} (j = 1, 2, ..., N_r)$  denotes the *j*th row of **E** that corresponds to the feature representation of the *j*th station, and then the 1-D discrete convolution is calculated as follows:

$$\mathbf{f}_{i,j}[t] = \sum_{m=1}^{C_E} \sum_{n=1}^k \mathbf{e}_j[t+n,m] \mathbf{K}_i[1,n,m] + b_i.$$
 (7)

Here, the resulting feature vector, denoted as  $\mathbf{f}_{i,j} \in \mathbb{R}^{T'}$ , corresponds to the jth row of  $\mathbf{F}_i$ , and [] denotes the element at the corresponding position in the vector or matrix by index. Note that as the convolutional kernel slides over  $\mathbf{E}$ , the waveforms from each station separately undergo the same processing, with flexibility in handling a varying number of stations. One convolutional layer consists of  $C_F$  sets of  $\mathbf{K}_i$  and  $b_i$ , and all the output feature maps are concatenated to form the final feature map, denoted as  $\mathbf{F} \in \mathbb{R}^{N_r \times T' \times C_F}$ . As shown in Fig. 1, the number of convolution kernels in each block gradually increases from 8 to 128 to enable reliable extraction of higher level abstractions.

A max-pooling operation is applied to the features extracted by the convolution layer to bring down the model complexity and improve the generalization performance. It also facilitates the model to extract multiscale features by gradually increasing the receptive field. As with convolution, the pooling process is employed in the temporal dimension only. Each pooling layer halves the time dimension of the input feature map, reducing the number of outputs needed to be processed by the leaky ReLU activation function that follows. After seven pooling operations, the size of the time dimension is reduced from 128 to 1. Therefore, if the temporal dimension is omitted, the ultimate feature map of the CNN module can be represented as  $\mathbf{F}_c \in \mathbb{R}^{N_r \times C_c}$ , where  $C_c$  is the number of filters in the last convolutional layer (Fig. 1).

Before entering the graph module, the features of each station extracted by the CNN are combined with the 3-D positional information of the associated station. Let  $\mathbf{f}_{c,i} \in \mathbb{R}^{C_c}$  be the feature vector of the *i*th station, i.e., the *i*th row of  $\mathbf{F}_c$ ; thus, a new vector  $\mathbf{f}_i \in \mathbb{R}^{C_c+3}$  is generated as follows (Fig. 1):

$$\mathbf{f}_i = \mathbf{f}_{c,i} \| \mathbf{s}_i \tag{8}$$

where  $\mathbf{s}_i \in \mathbb{R}^3$  is the *i*th row of  $\mathbf{S}$  and || denotes concatenation. The ultimate station-specific characteristic vector for the *i*th station, denoted as  $\mathbf{h}_i \in \mathbb{R}^{N_f}$ , is obtained after a two-layer fully connected network that further fuses the extracted features and the positional information. Here, the length of  $\mathbf{h}_i$  is  $N_f$ , which depends on the number of units in the last layer of the fully connected network. In our model, this is actually implemented by  $1 \times 1$  convolution, where each filter represents a hidden unit in the fully connected layer.

2) Graph Module: As with van den Ende and Ampuero [26], whose work has been a great inspiration for our hybrid model, we consider each station as a node on a graph, where the initial node feature of the ith station is  $\mathbf{h}_i$ . The graph module is responsible for generating higher level representation by aggregating the feature vectors extracted from all available stations. The graph module in our model contains two branches: one using a GAT and the other using a simple max aggregator. We apply spatial dropout in both branches during training to simulate scenarios where data from a few stations are missing.

<span id="page-4-3"></span><span id="page-4-2"></span><span id="page-4-1"></span>GAT is a type of GNN that has recently emerged as a powerful tool in graph learning tasks [43], [50]. We chose GAT over other GNNs, such as GCN [51] and GraphSAGE [52], mainly due to the following considerations: Most GNNs rely on a predefined adjacent matrix to perform graph calculations, but for nodes like seismic stations, establishing such a matrix

is not clear and straightforward. The attention mechanism of GAT enables learning adaptive weights for neighbor nodes during aggregation. Therefore, through the global attention mechanism, where all stations are considered connected to one another, GAT generates an adjacent matrix in a learnable manner, thus avoiding the problems that exist when using other types of GNNs. Besides, this mechanism aligns well with the characteristics of multistation seismic source characterization, where certain stations may hold more relevant information for the desired source parameters.

In the branch with a GAT, the feature of the *i*th node is updated based on the information from its neighbors as follows:

$$\mathbf{h}_{i}^{(l)} = \text{LeakyReLU}\left(\sum_{j=1}^{N_{r}} \alpha_{ij}^{(l)} \mathbf{Q}^{(l)} \mathbf{h}_{j}^{(l-1)}\right)$$
(9)

where (l) indicates that the associated parameters belong to the lth GAT layer. Here,  $\mathbf{h}_i^{(l)} \in \mathbb{R}^{N_l}$  and  $\mathbf{h}_j^{(l-1)} \in \mathbb{R}^{N_{l-1}}$  are node feature vectors, and we set  $\mathbf{h}_i^{(0)} = \mathbf{h}_i$ .  $\mathbf{Q} \in \mathbb{R}^{N_l \times N_{l-1}}$  is a trainable weight matrix to make linear transformations to node feature vectors. The attention score between the ith and jth stations, denoted as  $\alpha_{ij}^{(l)}$ , is derived after a softmax operation, as follows:

$$\alpha_{ij}^{(l)} = \frac{\exp\left(\operatorname{LeakyReLU}\left(\mathbf{v}^{(l)T}\left(\mathbf{Q}^{(l)}\mathbf{h}_{i}^{(l-1)} \middle\| \mathbf{Q}^{(l)}\mathbf{h}_{j}^{(l-1)}\right)\right)\right)}{\sum_{k=1}^{N_{r}} \exp\left(\operatorname{LeakyReLU}\left(\mathbf{v}^{(l)T}\left(\mathbf{Q}^{(l)}\mathbf{h}_{i}^{(l-1)} \middle\| \mathbf{Q}^{(l)}\mathbf{h}_{k}^{(l-1)}\right)\right)\right)}$$
(10)

where  $\mathbf{v}^{(l)} \in \mathbb{R}^{2N_l}$  is a trainable vector to perform dot product with the concatenation of  $\mathbf{Q}^{(l)}\mathbf{h}_i^{(l-1)}$  and  $\mathbf{Q}^{(l)}\mathbf{h}_j^{(l-1)}$ . The attention weights calculated can represent the relationship between two nodes. Our hybrid model involves a two-layer GAT. Before performing the second graph attention calculation, an event token vector with all elements set to one, represented as  $\mathbf{h}_0^{(1)}$ , is added to gather information from all stations. The resulting updated feature vector of the event token node, designated as  $\mathbf{h}_0^{(2)}$ , serves as the final output of the GAT branch.

The branch with a max aggregator retains the information of the station with the maximum value on each component. This can be represented as follows:

$$\mathbf{h}' = \text{element-wise max}_i \{ \mathbf{h}_i \} \tag{11}$$

where  $\mathbf{h}' \in \mathbb{R}^{N_f}$  denotes the feature representation after max aggregation. The output of the two branches is added to form the output of the whole graph module, which is denoted as follows:

<span id="page-5-0"></span>
$$\mathbf{f}_g = \mathbf{h}_0^{(2)} + \mathbf{h}'. \tag{12}$$

Note that to make the vector summation permissible, we set the dimension of the output feature vector of the GAT (i.e.,  $N_2$ ) equal to the dimension of the output feature vector of the max aggregator (i.e.,  $N_f$ ).

3) MDN Module: Our model is terminated with a two-layer fully connected MDN, a special neural network proposed by Bishop [53]. The MDN is capable of producing an approximation of the PDF for the parameters of interest,

modeled by a Gaussian mixture model (GMM). In this study, the MDN is designed to output the 1-D marginal posterior PDF of each source parameter, rather than the joint PDF of two or more parameters. This treatment is underpinned by a combination of considerations, including the ease it offers in implementation, the observed enhancement in parameter-wise performance, and the difficulty associated with visualizing and interpreting PDFs in higher dimensional space. Besides, our preliminary experiments involving 2-D PDFs revealed that while correlations existed for certain parameters, the peak positions consistently matched those obtained from the 1-D PDFs for most cases. The GMM of the parameter  $m_p$  can be expressed mathematically as a linear combination of K Gaussian kernels, represented as a parametric PDF model

$$p(m_p) = \sum_{k=1}^{K} \pi_{p,k} \mathcal{N}(m_p | \mu_{p,k}, \sigma_{p,k})$$
(13)

where  $\mathcal{N}(m_p|\mu_{p,k}, \sigma_{p,k})$  denotes the PDF of a 1-D Gaussian distribution centered at  $\mu_{p,k}$  with standard deviation  $\sigma_{p,k}$ . The outputs of the MDN include the parameters  $\pi_{p,k}(\mathbf{X}, \mathbf{W})$ ,  $\mu_{p,k}(\mathbf{X}, \mathbf{W})$ , and  $\sigma_{p,k}(\mathbf{X}, \mathbf{W})$  required to characterize a GMM. Note that the reliance of these GMM parameters on the input observables  $\mathbf{X}$  and trainable network parameters  $\mathbf{W}$  will be omitted hereafter for notational simplicity.

As illustrated in Fig. 1, for each source parameter, 3K nodes should be placed in the final output layer (we set K=5 in our experiments), and the raw outputs must then be processed to satisfy the requirements for the GMM parameters. The mixture coefficient  $\pi_{p,k}$  must take values between 0 and 1, and sum up to one, which can be achieved by applying softmax to the K outputs, denoted as  $y_{p,k}^{\pi}$ , that correspond to the mixture coefficients

$$\pi_{p,k} = \frac{\exp(y_{p,k}^{\pi} - \max_{j}(y_{p,j}^{\pi}))}{\sum_{i=1}^{K} \exp(y_{p,i}^{\pi} - \max_{j}(y_{p,j}^{\pi}))}.$$
 (14)

Note that all  $y_{p,k}^{\pi}$  are subtracted from their maximum value to avoid extremely large values caused by the exponentiation operation. The outputs assigned to calculate the standard deviation, denoted as  $y_{p,k}^{\sigma}$ , are processed as follows to ensure positive values:

$$\sigma_{p,k} = \ln(\exp(y_{p,k}^{\sigma}) + 1). \tag{15}$$

There are no specific restrictions on the outputs for  $\mu_{p,k}$ , and therefore, these outputs, denoted as  $y_{p,k}^{\mu}$ , can be used directly without any additional modifications. Notably, to enable stable model training, we normalize each source parameter to the range of -1 to 1 based on its maximum and minimum values. As such, the originally obtained posterior PDF is defined on this interval and needs to be rescaled to get the actual one.

#### D. Loss Function and Training

Given inputs collected from multiple stations, the 3K parameters of a GMM can be calculated to characterize the posterior PDF of the source parameter  $m_p$  through the forward propagation in the constructed model. The trainable

parameters, denoted as **W**, in the network, are updated by minimizing the negative log-likelihood loss (NLL) function defined as follows:

$$L(\mathbf{W}; \mathcal{D}_{tr}) = -\frac{1}{N_{tr}} \sum_{i=1}^{N_{tr}} \log \left[ \sum_{k=1}^{K} \pi_{p,k} \mathcal{N}\left(m_{p,i}^{t} \middle| \mu_{p,k}, \sigma_{p,k}\right) \right]$$
(16)

using error backpropagation. To accomplish this, we use the Adam optimizer with a learning rate of  $5 \times 10^{-4}$ . In (16),  $\mathcal{D}_{tr} = \{(\mathbf{X}_i, m_{p,i}^t)\}_{i=1}^{N_{tr}}$  denotes the training dataset, consisting of  $N_{tr}$  samples with synthetic observations  $\mathbf{X}_i$  and the ground-truth value  $m_{p,i}^t$ . An independent validation set  $\mathcal{D}_{val}$  is introduced and monitored during training to prevent overfitting. The maximum number of iterations is set to 100, but the training will terminate in advance if the minimum validation loss does not decrease for ten consecutive epochs.

We use ensemble learning by training and combining multiple individual models to improve model performance and robustness. Integrating multiple MDNs into an ensemble is equivalent to increasing the number of Gaussian kernels in the GMM, which can reduce the risk of overfitting and produce more robust probabilistic estimates. An ensemble of 15 models is trained separately for each source parameter and the final PDF is obtained as the weighted average of their estimations. The weight of the *i*th model, denoted as  $\omega_i$ , is inversely proportional to its corresponding test loss,  $L_i(\mathbf{W}_i^*; \mathcal{D}_{test})$ , calculated as follows:

$$\omega_i = \exp(-L_i(\mathbf{W}_i^*; \mathcal{D}_{\text{test}})). \tag{17}$$

#### <span id="page-6-3"></span>E. Evaluation Metrics

The coefficient of determination ( $R^2$ ) and normalized rootmean-square error (NRMSE), which are typically used for the evaluation of deterministic regression models that only output a fixed point value, are calculated to evaluate the performance of the trained model ensembles. These two metrics provide different perspectives on the overall discrepancy between the ground-truth and the estimated values.

 $R^2$  and NRMSE, however, tell nothing about the performance of probabilistic prediction. To take the full probabilistic results into account, we use Kullback–Leibler (KL) divergence  $(D_{\rm KL})$  as an additional evaluation metric for the probabilistic estimates.  $D_{\rm KL}$  gauges the resemblance between two probability distributions, which, in our case, is the measure between the prior distribution and the derived posterior distribution, calculated as follows:

$$D_{\text{KL}}(p_{\mathbf{W}}(m_p|\mathbf{X}), p(m_p))$$

$$= \int_{m_p} \ln\left(\frac{p_{\mathbf{W}}(m_p|\mathbf{X})}{p(m_p)}\right) p_{\mathbf{W}}(m_p|\mathbf{X}) dm_p$$
(18)

where  $p_{\mathbf{W}}(m_p|\mathbf{X})$  denotes the posterior PDF given by the trained DL model, and  $p(m_p)$  is the prior uniform PDF of source parameter  $m_p$ .  $D_{\mathrm{KL}}$  is indicative of the information gain after presenting the input  $\mathbf{X}$  to the DL model.

Since  $D_{\rm KL}$  does not access the correctness of the estimate, we also calculate the continuous ranked probability scores

<span id="page-6-2"></span><span id="page-6-1"></span>![](_page_6_Figure_13.jpeg)

Fig. 2. Tectonic setting in the Eastern California Shear Zone. The purple box indicates the study region within which virtual earthquake sources are generated. Red inverted triangles and blue triangles denote the locations of seismic and HR-GNSS stations, respectively. The epicenter of the 2019 Mw 7.1 Ridgecrest earthquake from the USGS catalog is marked by the yellow star attached with the best-fitting DC FM from USGS (red beach ball).

(CRPSs) to further evaluate the performance of probabilistic inference. The CRPS is defined as follows:

$$CRPS(F(m_p), m_p^t) = \int_{-\infty}^{+\infty} \left[ F(m_p) - H(m_p - m_p^t) \right]^2 dm_p$$
 (19)

where  $F(m_p)$  is the cumulative distribution function (cdf) of the derived posterior distribution of  $m_p$  and  $H(m_p - m_p^t)$  represents the Heaviside function at  $m_p^t$ . The CRPS measures the discrepancy between the cdf of the predicted probability distribution and the ideal ground-truth cdf and can be considered as a generalization of mean absolute error (MAE) in a probabilistic sense. To enable a direct comparison of the model performance in estimating different parameters, we compute the CRPS based on the unrecovered probability distribution defined on [-1, 1].

Overall, these evaluation metrics allow us to assess the performance of the hybrid model in both deterministic and probabilistic aspects.

# IV. MODEL PERFORMANCE ON SYNTHETIC TEST DATASET

#### <span id="page-6-0"></span>A. Background, Constraints, and Settings

In July 2019, a damaging earthquake sequence rattled the northeast of Ridgecrest city, located within the central Eastern California Shear Zone (ECSZ) (Fig. 2). The Mw 7.1 main-shock, which occurred on July 6, 2019 at 03:19:53 UTC, ruptured a series of NW–SE-striking faults in a right-lateral sense, giving rise to a rupture zone with a total length of  $\sim$ 50 km. It is suggested that the mainshock, along with numerous foreshocks and aftershocks, occurred on an immature

<span id="page-7-0"></span>TABLE II
PERFORMANCE OF THE PROPOSED HYBRID MODEL WITHIN
THE SYNTHETIC TEST DATASET

| Model    | Metric         | φ      | λ      | h      | $M_{\rm w}$ | К      | δ      | $\sigma$ |
|----------|----------------|--------|--------|--------|-------------|--------|--------|----------|
| Proposed | R <sup>2</sup> | 0.998  | 0.997  | 0.958  | 0.998       | 0.713  | 0.876  | 0.879    |
| Hybrid   | NRMSE          | 0.013  | 0.017  | 0.060  | 0.010       | 0.155  | 0.101  | 0.100    |
| Model    | CRPS           | 0.018  | 0.021  | 0.102  | 0.013       | 0.091  | 0.090  | 0.090    |
|          | $D_{KL}$       | 2.79   | 2.46   | 1.60   | 2.96        | 2.58   | 1.60   | 2.08     |
|          | NLL            | -2.038 | -1.788 | -0.627 | -2.341      | -1.763 | -0.803 | -0.861   |

fault system with comparatively complex geometry [4], [54]. In this section, we generate synthetic samples based on the realistic distribution of seismic stations (i.e., the 20 broadband seismometers denoted as red inverted triangles in Fig. 2) in the Ridgecrest area to assess the overall performance of our proposed hybrid DL model.

A sufficient number of samples with a random combination of model parameters drawn from predefined prior distributions need to be simulated for model training. We assume no prior information on the source parameters to account for situations where ruptures take place on previously unmapped faults, as with the Ridgecrest case. Thus, the prior probability density of each parameter is uniformly distributed over the range of its admissible values. The area monitored was a  $1.5^{\circ} \times 1.5^{\circ}$  box covering longitudes 117.0°W to 118.5°W and latitudes 35°N to 36.5°N (the purple box in Fig. 2), within which the epicenter of the virtual sources lay. The hypocentral depth can vary from 1 to 20 km. The strike and dip angles can be assigned arbitrarily within their defined values, i.e.,  $0 < \kappa < 2\pi$ ,  $0 < \kappa$  $\delta < \pi/2$ , respectively, representing any geometry of a planar fault. As the ECSZ is dominated by a series of dextral strikeslip faultings, we confine the type-governing parameter  $\sigma$  to the range between  $\pi/2$  and  $3\pi/2$  so as to avoid duplications caused by the confusion between the actual fault and auxiliary plane. We herein focus on moderate to strong earthquakes with Mw between 5.0 and 8.0 only. The lower boundary is chosen according to the fact that the waveforms generated by smaller events are dominated by high-frequency components that cannot be accurately modeled using a simple 1-D velocity structure and the employed forward strategy. Although the half duration is not included in the source parameter vector, we drew the scale factor a in (2) from a Gaussian distribution centered at 1.05 with a standard deviation of 0.1 to increase the variability of the simulated samples.

A dataset comprising 50 000 samples, each with randomly assigned source parameters and the associated synthetic waveforms, was generated. Among these samples, 90% or 45 000, were allocated for training, while the remaining 10% were set aside for validation. The synthetic seismic waveforms were filtered between 0.01 and 0.1 Hz, before being processed as described in Section III-B.

#### <span id="page-7-2"></span>B. Evaluation and Resolvability Analysis

The model ensembles trained with the synthetic data simulated at the 20 seismic stations were applied to a test set containing 5000 synthetic samples that were not included during training and validation. The evaluation metrics introduced in Section III-E were calculated and are enumerated in Table II to evaluate the accuracy of both point and probabilistic

<span id="page-7-3"></span><span id="page-7-1"></span>![](_page_7_Figure_9.jpeg)

Fig. 3. Cross-plots of the estimated mode given by the hybrid model versus the ground-truth values for all the seven source parameters within the synthetic test set generated at the 20 broadband seismic stations.

estimates. The cross-plots in Fig. 3 illustrate the correlations between the estimated and ground-truth values for all the seven source parameters, where the dots are color-coded by the corresponding information gain  $(D_{\rm KL})$ . Meanwhile, the rescaled MAE statistics in different value intervals of each parameter are presented above the cross-plot, with the gross MAE highlighted by the dashed orange line.

As evidenced by the concentration of dots around the identity line in Fig. 3, the predicted values for all parameters, particularly the latitude and longitude of the epicenter and Mw that are the most urgently needed for strong ground motion predictions, exhibit a high degree of agreement with the target values. The evaluation metrics in Table II support this finding, with  $R^2 > 0.995$  for latitude, longitude, and Mw, and >0.85 for parameters other than strike. The model displays a tendency to overestimate MAGs for smaller earthquakes while underestimating MAGs for stronger events, but both are within an acceptable range of no more than 0.05 magnitude units (m.u.). The depth, though exhibiting more scattered characteristics in the cross-plot (Fig. 3), is better resolved than FM parameters (Table II).

The relatively lower  $R^2$  (0.713) and higher NRMSE (0.155) registered when estimating the strike angles indicate a worse performance in terms of point estimates. This can be partly attributed to the fact that a minor deviation in a geometric sense can result in a considerable error mathematically when the target is around 0 or  $2\pi$ , as is apparent from the MAE statistics of the strike angles (Fig. 3). Additionally, for some samples, the obtained posterior PDFs were bimodal, with the position of the higher peak deviating from the target value by  $\sim \pm 180^{\circ}$ , while the lower peak still coincided with the target [Fig. 4(a)]. Nevertheless, in a probabilistic sense,

<span id="page-8-0"></span>![](_page_8_Figure_2.jpeg)

Fig. 4. Analysis of samples with misestimated FM parameters: (a)–(c) analysis of strike, dip, and rake angle, respectively. In each subplot, a cross-plot same as that in Fig. [3,](#page-7-1) but color coded by dip or rake angles is presented. Additionally, for each parameter, five misestimated samples are provided with corresponding FMs and target labels denoted by the vertical green lines. The histograms of the distribution of the remaining two parameters of samples with a specific misestimated parameter are shown below the corresponding cross-plot.

the strike is better resolved, exhibiting relatively improved CRPS, *D*KL, and NLL (Table [II\)](#page-7-0). In spite of a few misestimates caused by the bimodal nature, the dip and rake angles can be correctly estimated. The comprehensive evaluation of both point and probabilistic estimates, as summarized in Table [II,](#page-7-0) shows that the established hybrid model demonstrated excellent performance for estimating epicenter LOC and MAG, followed by depth, strike and rake, and finally, dip angle.

The samples with misestimated FM parameters are further analyzed in Fig. [4.](#page-8-0) It was observed that a majority of samples whose strike estimates deviated ±180◦ from the true targets have high dip angles [Fig. [4\(a\)\]](#page-8-0). Upon examining the posterior PDFs of five samples with misestimated strikes [Fig. [4\(a\)\]](#page-8-0), we noticed that the true target values also lie within the range of high probability. The misestimated strike is either caused by the ambiguity between the auxiliary plane and the actual fault plane for dip-slip (normal or thrust) events or the difficulty distinguishing the dipping orientation for strikeslip earthquakes. Additionally, the model is more likely to produce incorrect dip estimates that add up to 90◦ with target values for dip-slip events [Fig. [4\(b\)\]](#page-8-0). In the case of rake, again, events with high dip angles tended to be endowed with erroneous estimates that were the opposite of the true values. As indicated by the relatively larger distance from the identity line and the severe mode collapse in Fig. [4\(c\),](#page-8-0) the resolution of rake angles for events with low dip angles was comparatively poor. A similar situation was observed for strike angles. One possible explanation is that for such flat-lying events, the definitions of strike and rake angles are unclear, and the corresponding radiation patterns are less influenced by these two parameters. It is worth noting that such flat-lying earthquakes are nearly nonexistent in reality and therefore our proposed framework is readily applicable in the vast majority of real-world scenarios.

#### *C. Comparison to Benchmark Models*

To illustrate the benefits of the design employed for the proposed hybrid model, we used three ablated versions (namely, MLP, noMDN, and MDN-Sin) and the FMNet [\[35\]](#page-15-2) as our benchmarks for comparison. We refer to the ablated version that substitutes the CNN module with a basic two-layer multilayer perceptron (MLP) as the MLP model. The noMDN model retains the CNN and graph modules in the hybrid model but omits the MDN component. As a result, it only outputs a single point estimate rather than the GMM coefficients for each parameter, and the mean squared error is utilized as the loss function. MDN-Sin refers to the ablated version that has only one Gaussian kernel in the MDN module. FMNet, originally designed for the determination of FMs, takes filtered waveforms that have been normalized based on the maximum amplitude and aligned with P-wave arrivals as input. Consequently, its utility for MAG and LOC determination is being limited. In our experiments, 128-s waveforms after the origin time were used as input to FMNet instead, to make it applicable to the LOC estimation task. The FMNet models used for FM and LOC determination were trained separately.

Table [III](#page-9-0) summarizes the comparison of these benchmark models in terms of both deterministic and probabilistic evaluation metrics. The estimation results of these models for depth, strike, and dip are shown in the form of cross-plots in Fig. [5.](#page-9-1) (The results for all source parameters can be found in Supplementary Figs. S1–S4.) Compared to the hybrid model, the MLP, though with much more trainable parameters, experienced a significant performance degradation. In particular, it is evident from the considerably low information gain (Table [III\)](#page-9-0) and the scattered distribution (Fig. [5\)](#page-9-1) that MLP poorly resolved the depth that could be constrained reasonably well with the hybrid model. The main contributor to the superiority of the hybrid model over MLP is the utilization of the feature extraction carried out by the convolutional layers.

<span id="page-9-0"></span>TABLE III PERFORMANCE COMPARISON OF BENCHMARK MODELS WITHIN THE SYNTHETIC TEST DATASET

| Model | Metric         | φ      | λ      | h      | $M_w$  | K      | δ      | $\sigma$ |
|-------|----------------|--------|--------|--------|--------|--------|--------|----------|
| MLP   | $\mathbb{R}^2$ | 0.994  | 0.986  | 0.687  | 0.996  | 0.351  | 0.629  | 0.765    |
|       | NRMSE          | 0.022  | 0.033  | 0.163  | 0.018  | 0.234  | 0.175  | 0.140    |
|       | CRPS           | 0.030  | 0.043  | 0.188  | 0.024  | 0.167  | 0.169  | 0.147    |
|       | $D_{KL}$       | 2.34   | 2.01   | 1.14   | 2.55   | 1.09   | 0.75   | 1.77     |
|       | NLL            | -1.449 | -1.056 | 0.311  | -1.712 | -0.669 | 0.077  | -0.006   |
| noMDN | R <sup>2</sup> | 0.997  | 0.997  | 0.955  | 0.998  | 0.733  | 0.892  | 0.904    |
|       | NRMSE          | 0.016  | 0.015  | 0.062  | 0.013  | 0.150  | 0.094  | 0.090    |
| MDN-  | R <sup>2</sup> | 0.997  | 0.997  | 0.966  | 0.998  | 0.737  | 0.884  | 0.925    |
| Sin   | NRMSE          | 0.015  | 0.015  | 0.054  | 0.012  | 0.149  | 0.098  | 0.079    |
|       | CRPS           | 0.017  | 0.020  | 0.072  | 0.024  | 0.145  | 0.108  | 0.081    |
|       | $D_{KL}$       | 2.67   | 2.47   | 1.75   | 2.89   | 1.61   | 1.25   | 2.02     |
|       | NLL            | -1.989 | -1.890 | -0.590 | -2.214 | -0.390 | -0.315 | -0.676   |
| FMNet | R <sup>2</sup> | 0.994  | 0.988  | 0.897  |        | 0.656  | 0.867  | 0.909    |
|       | NRMSE          | 0.022  | 0.031  | 0.093  |        | 0.170  | 0.105  | 0.987    |
|       | $D_{KL}$       | 1.12   | 1.11   | 1.03   |        | 1.42   | 1.42   | 1.42     |

<span id="page-9-1"></span>![](_page_9_Figure_4.jpeg)

Fig. 5. Same as Fig. [3](#page-7-1) but based on predictions of the four benchmark models. Only the results of depth, strike, and dip are provided. The results of noMDN are not color coded by information gain since only point estimates are available.

The 1-D convolution employed not only brings down the model complexity but also, to a certain extent, captures the temporal dependencies of the displacement time series.

The noMDN and MDN-Sin models achieved comparable accuracy with the hybrid model when estimating LOC and MAG (Figs. S2 and S3). However, for the strike angle, a more scattered distribution can be seen in Fig. [5.](#page-9-1) For samples possessing two candidate strike angles that deviate from each other by 180◦ , though registering similar *R* 2 and NRMSE with the proposed hybrid model, both of these models tended to give the average value of the two peaks. For the emergency response to earthquake hazards, misestimates due to the

<span id="page-9-2"></span>![](_page_9_Figure_8.jpeg)

Fig. 6. Comparison of: (a) epicentral distance errors and (b) Kagan angles on the test data generated at the 20 seismic stations by histogram for the proposed hybrid model and the four benchmark models.

nonunique nature of inversion are more acceptable than errors that merely deviate from the target value because the former will generate a radiation pattern similar to that generated by the true value. In particular, the samples with the strike estimates given by MDN-Sin deviating from the true value registered a very low *D*KL, indicating that the corresponding estimates are subject to large uncertainties. Similar cases could be seen in the estimation results of dip and rake angles given by these two models. The exceptionally similar patterns of point estimates given by noMDN and MDN-Sin indicate that the MDN with only one Gaussian kernel is unable to capture potential multimodality in the posterior probability distribution, even if an ensemble consisting of 15 MDNs was used for each parameter. The comparison of these two models with the hybrid model illustrates that models that can capture the underlying multimodality help to lead to healthier estimates for FM parameters.

Table [III](#page-9-0) and Fig. [5](#page-9-1) show that the FMNet exhibits superior feature extraction ability in comparison to the MLP model. However, its performance appears slightly inferior to the other three models that involve a CNN module, since it confronts the simultaneous optimization of three source parameters. Furthermore, the FMNet can model the multimodality of the FM parameters. Nonetheless, dependent upon the preassigned standard deviation for the training labels, the probabilistic estimates of different samples and even different source parameters given by the FMNet exhibit similar *D*KL values. This implies that the associated uncertainties obtained are subjective and may not accurately depict the realistic distribution.

<span id="page-9-3"></span>The epicentral distance errors and Kagan angles [\[55\]](#page-15-22) between the predicted and the ground-truth values are displayed as histograms in Fig. [6](#page-9-2) to further assess the accuracy of the estimated epicentral LOC and FM for both the proposed hybrid model and the four benchmark models. The hybrid model outperformed all the benchmark models in both tasks with an average epicentral discrepancy of 2.5 km and an average Kagan angle of 10◦ , as evidenced by its histograms exhibiting a higher peak at approximately zero. While the noMDN and MDN-Sin models demonstrated comparable performance for epicenter estimation, they exhibited inferior accuracy for FM parameters. Conversely, the FMNet model achieved suboptimal performance in the FM estimation task but registered degraded performance for epicentral

<span id="page-10-1"></span>TABLE IV PERFORMANCE COMPARISON WITHIN THE SYNTHETIC TEST DATASET IN DATA MISSING SCENARIOS

| Model      | Metric         | φ     | λ     | h      | $M_w$ | κ     | δ     | σ     |
|------------|----------------|-------|-------|--------|-------|-------|-------|-------|
| Proposed   | R <sup>2</sup> | 0.981 | 0.939 | 0.848  | 0.998 | 0.608 | 0.757 | 0.869 |
| Hybrid     | NRMSE          | 0.040 | 0.055 | 0.114  | 0.014 | 0.182 | 0.143 | 0.105 |
| Model      | CRPS           | 0.045 | 0.066 | 0.142  | 0.020 | 0.128 | 0.117 | 0.079 |
|            | $D_{KL}$       | 2.65  | 2.10  | 1.56   | 2.81  | 2.51  | 1.34  | 2.16  |
| Model      | R <sup>2</sup> | 0.978 | 0.930 | 0.808  | 0.998 | 0.584 | 0.787 | 0.765 |
| with a     | NRMSE          | 0.043 | 0.076 | 0.128  | 0.013 | 0.187 | 0.133 | 0.140 |
| Max-       | CRPS           | 0.045 | 0.060 | 0.147  | 0.020 | 0.124 | 0.123 | 0.117 |
| aggregator | $D_{KL}$       | 2.65  | 2.27  | 1.45   | 2.75  | 2.16  | 1.44  | 1.94  |
| noGNN      | R <sup>2</sup> | 0.127 | 0.044 | -2.254 | 0.179 | 0.359 | 0.321 | 0.320 |
|            | NRMSE          | 0.273 | 0.280 | 0.525  | 0.261 | 0.232 | 0.236 | 0.238 |
|            | CRPS           | 0.391 | 0.400 | 0.805  | 0.497 | 0.302 | 0.295 | 0.234 |
|            | $D_{KL}$       | 1.04  | 1.06  | 2.12   | 2.16  | 1.27  | 0.43  | 1.86  |

LOC. To summarize, the ability of a model to capture the multimodality has little impact on the estimation of epicentral LOC, but significantly affects the results of FM determination.

#### *D. Source Inversion in a Flexible Set of Stations*

The inclusion of the graph module in our model enables the determination of seismic source parameters in a more flexible configuration of stations. The information exchange and aggregation processes in the graph module are permutation invariant, allowing for the arrangement of inputs in any station order without affecting the final output. Furthermore, even with a few stations missing, the GAT branch can create effective feature representation by paying more attention to the stations with more information pertinent to the source parameters to be estimated, thereby reducing the sensitivity of the results to the number and coverage of available stations. These properties of the graph module can make our model more robust in real-time settings.

To assess the impact of the graph module, we herein compared our proposed model with two benchmark models: one without a graph module (referred to as "noGNN") and another with a GNN that employs a simple max aggregator in the graph module. We conducted these comparisons using the same test dataset, but assuming that the waveforms from ten randomly selected stations were missing. Our hybrid model can directly handle this scenario without special processing for missing data. In contrast, models without a graph module, require the missing data to be replaced with zeros to maintain the consistency of the input shape. While this simple treatment helps these models remain functional in situations with limited missing data, they will experience a malfunction due to the distortion of the input tensor as the data missing becomes more pronounced.

The evaluation results, presented in Table [IV](#page-10-1) along with cross-plots in Supplementary Figs. S5–S7, highlight the advantages of the graph module in our proposed hybrid model, especially in scenarios with severe data missing. In the case with a station missing rate of 50%, the noGNN model failed to estimate the posterior PDF for any source parameters due to its incapability of extracting necessary features (Table [IV](#page-10-1) and Fig. S7). Conversely, thanks to the addition of a graph module, both models with graph modules can still provide reasonable estimates (Table [IV\)](#page-10-1). Overall, our proposed hybrid model, outperformed the model with only a max aggregator (Figs. S5 and S6), primarily due to the improved modeling of spatial dependencies enabled by GAT. In terms of point estimation metrics, our model slightly improved the LOC estimation compared to the simple max-aggregated GNN, with the most significant improvement observed for depth estimation. A ∼20% improvement in estimating FM was observed in terms of the CRPS values. However, there is no significant difference between the magnitude estimates of the two GNN models, in terms of both point and probabilistic estimations, probably because the data itself already imposes strong constraints on magnitude estimation.

Supplementary Figs. S8–S12 illustrate our model's performance in scenarios with varying station missing ratios. As anticipated, model performance improved as the number of available stations increased. When only three randomly selected stations were available, most parameters could not be tightly constrained (Fig. S8). The magnitude was an exception, exhibiting smaller discrepancies from the ground-truth values. With eight available stations, our model generally provided reasonable estimates for most samples, albeit with larger uncertainties and deviations for rake angles. These observations suggest that our model remains effective even in scenarios with a station missing rate of up to 60%. As the number of stations increased to 16, the model performance (Fig. S12) closely approximated that achieved with data from 20 stations (Fig. [3\)](#page-7-1), due to the successful extraction of relevant features for most events.

#### V. APPLICATION TO REAL-WORLD CASES

#### <span id="page-10-0"></span>*A. Application to the 2019 Ridgecrest Earthquake Sequence*

The trained hybrid model was then applied to field data of the 2019 Ridgecrest earthquake sequence to validate its performance in real-world scenarios. In addition to the Mw 7.1 mainshock, there are four other events with *M* > 5 in the 2019 Ridgecrest earthquake sequence (including two foreshocks and two aftershocks). These moderate-to-strong events produced ground motions throughout the ECSZ, which were extensively recorded by the dense seismic networks. For simplicity, we will refer to these five events with *M* > 5 as *E*1 to *E*5 in the order of their occurrence, with *E*3 denoting the Mw 7.1 mainshock. Detailed information on these events can be found in Table [V.](#page-11-0) We collected field seismic waveforms from the 20 broadband stations (Fig. [2\)](#page-6-2) to estimate the source parameters of these events. The raw seismic recordings were converted into displacement waveforms by removing the instrument response and applying a bandpass filter between 0.01 and 0.1 Hz. The displacement waveforms were aligned to the original time of corresponding earthquakes and transformed into the three quantities outlined in Section [III-B.](#page-2-2) Supplementary Fig. S13 shows the original, filtered, and transformed waveforms of some selected stations.

<span id="page-10-4"></span><span id="page-10-3"></span><span id="page-10-2"></span>Fig. [7](#page-11-1) provides the estimated posterior PDFs for all the seven source parameters of the Mw 7.1 mainshock, with known targets reported by USGS, GCMT, and other studies [\[4\],](#page-14-3) [\[56\],](#page-15-23) [\[57\],](#page-15-24) [\[58\]](#page-15-25) denoted by vertical dashed lines in different colors as references (Detailed values are presented in Supplementary Table [II\)](#page-7-0). For all source parameters, the ranges to which high probability is assigned are generally compatible with the known targets, with the exception of a much shallower

<span id="page-11-1"></span>![](_page_11_Figure_2.jpeg)

Fig. 7. Obtained 1-D marginal posterior PDFs (solid black line) of (a) latitude, (b) longitude, (c) depth, (d) Mw, (e) strike, (f) dip, and (g) rake of the Mw 7.1 mainshock (E3) with corresponding information gain attached. The lightgray curve denotes the prediction of each model in the ensemble. The horizontal blue line denotes the prior PDF, and the vertical dashed lines with different colors highlight known target values reported by other agencies or studies. The green histograms are the results given by the McMC approach. The purple line denotes the posterior PDF obtained by using HR-GNSS displacement waveforms.

<span id="page-11-0"></span>TABLE V
POINT ESTIMATES GIVEN BY THE PROPOSED MODEL OF THE FIVE EVENTS WITH M > 5 IN THE 2019 RIDGECREST EARTHQUAKE SEQUENCE AND THEIR COMPARISON WITH THE USGS REPORTED ONES

| Event | Method                                     | φ           | λ            | h                         | $M_w$ | К         | δ                  | σ    |  |  |
|-------|--------------------------------------------|-------------|--------------|---------------------------|-------|-----------|--------------------|------|--|--|
| E1    | USGS                                       | 35.705      | -117.504     | 10.5                      | 6.39  | 137       | 86                 | 156  |  |  |
|       | DL-seis                                    | 35.706      | -117.495     | 8.9                       | 6.47  | 150       | 87                 | 150  |  |  |
|       | DL-GNSS                                    | 35.690      | -117.587     | 11.8                      | 6.35  | 314       | 86                 | 191  |  |  |
|       | Epicenter di                               | stance: 0.8 | km (seismic) |                           | Kag   | an angle: | 15° (seism         | ic)  |  |  |
|       |                                            | 7.7         | km (HR-GNS   | SS)                       |       |           | 16° (HR <b>-</b> C | NSS) |  |  |
|       | Origin time:                               | 2019-07-04  | 4T17:33:49Z  | (UTC)                     |       |           |                    |      |  |  |
| E2    | USGS                                       | 35.760      | -117.575     | 7.0                       | 5.37  | 313       | 75                 | 201  |  |  |
|       | DL-seis                                    | 35.764      | -117.542     | 9.3                       | 5.39  | 316       | 69                 | 202  |  |  |
|       | Epicenter di                               | stance: 3.0 | Kag          | Kagan angle: 7°           |       |           |                    |      |  |  |
|       | Origin time: 2019-07-05T11:07:53Z (UTC)    |             |              |                           |       |           |                    |      |  |  |
| E3    | USGS                                       | 35.770      | -117.599     | 8.0                       | 7.07  | 321       | 84                 | 189  |  |  |
|       | DL-seis                                    | 35.806      | -117.597     | 1.7                       | 7.02  | 318       | 87                 | 187  |  |  |
|       | DL-GNSS                                    | 35.772      | -117.592     | 2.2                       | 7.09  | 314       | 86                 | 189  |  |  |
|       | Epicenter di                               | stance: 4.0 | km (seismic) | Kagan angle: 5° (seismic) |       |           |                    |      |  |  |
|       | •                                          | 0.8         | km (HR-GNS   | 7° (HR-GNSS)              |       |           |                    |      |  |  |
|       | Origin time: 2019-07-06T03:19:53Z (UTC)    |             |              |                           |       |           |                    |      |  |  |
| E4    | USGS                                       | 35.901      | -117.750     | 5.0                       | 5.39  | 336       | 84                 | 200  |  |  |
|       | DL-seis                                    | 35.911      | -117.754     | 6.3                       | 5.42  | 330       | 84                 | 194  |  |  |
|       | Epicenter distance: 1.2 km Kagan angle: 8° |             |              |                           |       |           |                    |      |  |  |
|       | Origin time: 2019-07-06T03:47:53Z (UTC)    |             |              |                           |       |           |                    |      |  |  |
| E5    | USGS                                       | 35.910      | -117.685     | 7.4                       | 5.53  | 339       | 76                 | 205  |  |  |
|       | DL-seis                                    | 35.908      | -117.678     | 8.1                       | 5.56  | 158       | 67                 | 198  |  |  |
|       | Epicenter di                               | stance: 0.6 | km           | Kagan angle: 56°          |       |           |                    |      |  |  |
|       | Origin time:                               | 2019-07-0   | 5T04:18:55Z  | (UTC)                     |       |           |                    |      |  |  |

focal depth (h = 1.7 km) in comparison with those reported by USGS and GCMT using teleseismic data [Fig. 7(c)]. However, the focal depths derived from the double-difference relocation methods using local seismic arrival times favor a shallow value of <5 km [4], [56], [57] and are more consistent with that determined by our model. Considering that the long-period teleseismic waveforms are less sensitive to focal depth and thereby offer limited constraints on the depth of very shallow earthquakes, it seems that the depth of the Mw 7.1 mainshock given by our model is of fidelity.

The preferred FM (strike/dip/rake) for the mainshock given by our model is 318°/87°/187°, indicating that this event

was caused by the dextral dislocation on a steeply dipping fault. The concentrated probability density distribution and the consistency among the posterior PDFs generated by different models in the ensemble suggest that the strike angle of the Mw 7.1 mainshock can be well resolved. However, a value 180° smaller than the actual one also possessed a high probability density, implying that it is unclear whether the steep seismogenic fault of this event dips southwest or northeast conditioned on the available data, as both cases generate similar radiation patterns. Reliable estimates of dip and rake angles consistent with the known solutions could be obtained by weighted averaging the PDFs given by all models in the ensemble.

The LOC and FM estimated by our model for all five events with M > 5, along with comparisons with the USGSreported values, are presented in Fig. 8 and also summarized in Table V. Our model's estimated epicentral LOCs for these events closely align with the USGS-reported values, with discrepancies ranging from 0.6 to 4.0 km. Except for the mainshock discussed earlier, the estimated depths of the other four earthquakes differ from those reported by USGS by the similar order of magnitude as the epicenter estimates. These discrepancies are reasonable considering the differences in the data and velocity model used. The estimated FMs indicate that all five events exhibit strike-slip behavior with high dip angles, which are consistent with each other and in line with the results reported by USGS, with Kagan angles [55] less than  $15^{\circ}$  except for E5. For E5, our model gives a strike angle differing from the USGS-reported one by  $\sim$ 180° and a smaller dip angle, thus registering a considerably larger Kagan angle. This may be related to the fact that E5 has a more pronounced non-DC component. These results generally underscore the effectiveness and robustness of our model when applied to real-world data. The estimated posterior PDFs for E1, E2,

<span id="page-12-1"></span>![](_page_12_Figure_2.jpeg)

Fig. 8. Visualization of the ultimate point estimates of the five events with *M* > 5 in the 2019 Ridgecrest earthquake sequence. The red stars denote the locations given by USGS, while the blue dots represent the locations estimated by our proposed hybrid model. The lines between each star-dot pair indicate the corresponding LOC estimation errors. The best-fitting dc FM from USGS and estimated ones are attached as red and blue beach balls, respectively.

*E*4, and *E*5 are provided in Supplementary Figs. S14–S17, respectively.

#### *B. More Real-World Cases*

We conducted further validation to access the robustness and reliability of our proposed hybrid DL architecture by testing it on a broader set of real-world earthquakes. Specially, we employed the proposed hybrid model to estimate source parameters for three distinct representative earthquakes from regions with diverse tectonic settings: the 2011 Mw 7.1 Miyagi earthquake (Japan), the 2021 Ms 6.4 Yangbi (Dali, China) earthquake, and the Mw 5.9 2021 Antelope Valley earthquake (CA, USA). Among these three earthquakes, the first one was a thrust event with a depth > 40 km, occurring at the boundary between the Eurasian plate and the Pacific plate; the second one took place in the Sichuan–Yunnan region of southwestern China and was characterized by strike-slip behavior; the third one was a normal faulting earthquake. To prepare the models for these real-world scenarios, we generated synthetic data for each earthquake using regional seismic network configurations and velocity structures. Notably, HR-GNSS waveforms were used for the Miyagi earthquake, while broadband seismic data were used for the other two events. Once the models were appropriately trained, they were then utilized to estimate the source parameters of these earthquakes.

Table [VI](#page-12-2) provides a summary of the point estimates of source parameters obtained from our DL model and their differences in comparison with the results reported by the USGS. It can be observed that, for the Yangbi earthquake and Antelope Valley earthquake, the source parameters estimated by our model align well with the results reported by USGS. However, for the Miyagi earthquake, due to its greater depth and the single-sided distribution of stations, there are apparent differences in the epicentral LOC and FM estimated by our model with the USGS results, but they remain within

TABLE VI

<span id="page-12-2"></span>POINT ESTIMATES GIVEN BY THE PROPOSED HYBRID MODEL OF THE THREE REPRESENTATIVE EARTHQUAKES AND THEIR COMPARISON WITH THE USGS REPORTED ONES

| Earthquake | Method                                  | φ             | λ        | h                | $M_{\rm w}$ | К   | δ  | σ   |  |  |
|------------|-----------------------------------------|---------------|----------|------------------|-------------|-----|----|-----|--|--|
| Miyagi     | USGS                                    | 38.276        | 141.588  | 42               | 7.09        | 210 | 52 | 98  |  |  |
|            | DL                                      | 38.257        | 141.364  | 34               | 7.12        | 192 | 44 | 91  |  |  |
|            | Epicente                                | r distance:   | 9.7 km   | Kagan ar         | igle: 16°   |     |    |     |  |  |
|            | Origin time: 2011-04-07T14:32:43Z (UTC) |               |          |                  |             |     |    |     |  |  |
| Yangbi     | USGS                                    | 25.727        | 100.008  | 9                | 6.1         | 135 | 82 | 195 |  |  |
|            | DL                                      | 25.712        | 99.993   | 11.5             | 619         | 140 | 78 | 183 |  |  |
|            | Epicente                                | r distance: 2 | 2.2 km   | Kagan angle: 11° |             |     |    |     |  |  |
|            | Origin time: 2021-05-21T13:48:37Z (UTC) |               |          |                  |             |     |    |     |  |  |
| Antelope   | USGS                                    | 38.508        | -119.500 | 7.5              | 5.93        | 358 | 44 | 258 |  |  |
| Valley     | DL                                      | 38.519        | -119.486 | 6.9              | 6.01        | 354 | 45 | 253 |  |  |
|            | Epicente                                | r distance:   | .7 km    | Kagan angle: 4°  |             |     |    |     |  |  |
|            | Origin time: 2021-07-08T22:49:48Z (UTC) |               |          |                  |             |     |    |     |  |  |

an acceptable range. Nonetheless, there is an ∼8-km depth estimation bias, which may be attributed to the insensitivity of HR-GNSS to hypocentral depth. The successful application of our proposed model to these diverse earthquakes, characterized by different tectonic structures and station configurations, underscores its strong generalizability and effectiveness.

#### <span id="page-12-4"></span><span id="page-12-3"></span>VI. DISCUSSION

#### <span id="page-12-0"></span>*A. Model Tests With HR-GNSS Data*

The widely deployed seismometers may suffer from mechanical saturation or clipping [Fig. S13(a), (g), and (m)], even during moderately strong earthquakes. Accelerometers, which directly record ground acceleration during large earthquakes, although not experiencing clipping, usually lead to baseline shifts in the displacement waveforms recovered through the double integration of the accelerograms due to instrumental tilt and rotation. In contrast, GNSS stations operating at high sampling rates (>1 Hz) faithfully record ground displacement waveforms by measuring the "pseudorange" between the receiver and the GNSS constellation [\[59\],](#page-15-26) [\[60\].](#page-15-27) Therefore, they are not plagued by either of the above issues, providing invaluable and unique information for the rapid characterization of strong earthquakes.

While we previously demonstrated the application of our model to HR-GNSS data in the case of the Miyagi earthquake, we will now present results for estimating the source parameters of the Mw 7.1 mainshock (*E*3) and the Mw 6.4 foreshock (*E*1) in the Ridgecrest earthquake sequence using our model and HR-GNSS data. Synthetic training data were simulated at the 15 GNSS stations (blue triangles in Fig. [2\)](#page-6-2). We generated the synthetic GNSS noise series directly from the reference model provided in [\[48\]](#page-15-15) for different quantile points. Unlike seismic data, both synthetic and field HR-GNSS data are not filtered. Fig. S18 showcases the model performance regarding latitude, strike, and dip estimation under this noise model. These results imply that our model can estimate source parameters for events with *M* > 6.5, if GNSS data are used.

<span id="page-12-5"></span>We utilized the field HR-GNSS displacement waveforms from [\[61\],](#page-15-28) which were processed using the real-time precise point positioning method, to retrieve posterior PDFs of source parameters for the Mw 7.1 mainshock and the Mw 6.4 foreshock. The obtained PDFs for these two events are, respectively, presented in Figs. [7](#page-11-1) and S14 as purple lines, and the estimated point values are summarized in Table [V.](#page-11-0)

For the Mw 7.1 mainshock, despite the greater uncertainty, the results obtained using HR-GNSS align well with those obtained using seismic waveforms and are compatible with the results from other studies or agencies. For the Mw 6.4 foreshock, although most parameters exhibit greater uncertainties compared to the Mw 7.1 mainshock due to the reduced SNR, but the results reported by USGS generally fall within the high probability density interval of the estimated PDF. The best-point estimates for this event, however, deviated a little further from the USGS reference results compared to those for the Mw 7.1 mainshock. It should be noted that since the given posterior PDF of hypocentral depth is nearly close to the prior uniform distribution, it seems unachievable to constrain the depth of the Mw 6.4 foreshock using our model and data from the 15 HR-GNSS stations.

These findings affirm the viability of our hybrid model with GNSS data. However, due to differences between seismic data and HR-GNSS data in sensitive frequency bands and other aspects, our model currently cannot simultaneously process both types of data. In the future, the integration of multimodal learning techniques and GNNs to fuse these two data sources may help leverage their respective advantages for a more comprehensive characterization of sources of large earthquakes.

#### *B. Comparison to the McMC Method*

To validate the robustness and reliability of our hybrid DL model in retrieving posterior PDF of earthquake source parameters, we conducted a parallel investigation employing the McMC algorithm for probabilistic seismic source inversion of the 2019 Mw 7.1 Ridgecrest earthquake. The McMCbased inversion involves sampling the posterior probability distribution of parameters to be estimated, given observed data. This approach inherently captures uncertainties and provides a probabilistic description of the source parameters. We utilized the sequential MC sampler implemented in the BEAT software [\[62\]](#page-15-29) to explore the solution space. The source parameters of the final 20 000 accepted samples obtained from the sampling are displayed in the form of histograms in Fig. [7.](#page-11-1)

<span id="page-13-1"></span>As shown in Fig. [7,](#page-11-1) the probabilistic outcomes obtained through McMC display a notable alignment with those generated by our DL model, although, for most parameters, the McMC method yields smaller uncertainties. The agreement between the distributions derived through McMC and our DL approach underscores the robustness of our DL framework in capturing the complexity of seismic sources and producing probabilistic estimates. Therefore, our method can serve as a viable alternative to the McMC method in scenarios where timeliness is crucial.

## *C. Learned Features*

Due to the black-box nature of DL, it is difficult to tell how the information in the inputs is utilized by the established model to accomplish the seismic source characterization task. The feature vector extracted after the CNN and graph modules, which can be deemed as a sparse representation encapsulated from the inputs, potentially provides insights into how the established network works. In [\[35\], i](#page-15-2)t was shown that for each sample, the CNN encoder learns a feature vector in

<span id="page-13-0"></span>![](_page_13_Figure_9.jpeg)

Fig. 9. PCA visualization of the extracted features of seven source parameters in the 2-D space. (a) 2-D PCA of the learned features for inferring latitude. Points in the reduced 2-D space are color-coded by (Left panel) latitude or (Right panel) longitude. (b) 2-D PCA of the learned features for inferring longitude. Points in the 2-D space are color-coded with (Left panel) longitude or (Right panel) latitude. (c) 2-D PCA of the learned features for inferring the remaining five source parameters. Points in the 2-D space are color-coded by the corresponding parameter itself.

a compact Euclidean space where the distance is equivalent to a measure of waveform similarity in the original input space. To further investigate this, we collected the output of the graph module, i.e., f*g*, a 128-D feature vector, from the model that registered the lowest test loss in the ensemble for each source parameter and projected it to a 2-D feature space using principal component analysis (PCA). The learned features of different source parameters are visualized in a 2-D plane (Fig. [9\)](#page-13-0) after dimensionality reduction.

The 2-D visualization plots in Fig. [9](#page-13-0) reveal that the latitude, longitude, depth, and Mw are more discriminable in the dimension-reduced feature space, indicating that more relevant information for determining these parameters is contained in the aggregated feature vector. Interestingly, it is possible to discriminate the longitude of a sample from its location in the 2-D feature space determined by the feature vectors used to estimate latitude and vice versa. This indicates that the information required to determine longitude and latitude is quite similar. The strike is differentiable based on the distribution of strike features although there are some mixtures or overlaps due to the ambiguity previously discussed in Section [IV-B.](#page-7-2) Besides, samples with strike angles from 0 to 2π generally follow a clockwise order on a circle in the 2-D feature space, which is intuitively in conformity with the definition of strike. Despite some overlaps, samples with different dip and rake angles are distinguishable in the respective 2-D space. These findings suggest that the CNN and graph modules we designed can effectively compress the raw input and extract a sparse feature representation relevant to the determination of earthquake source parameters.

#### VII. CONCLUSION

<span id="page-14-32"></span>In the present study, a hybrid DL model, sequentially packed with a CNN module, a graph module, and an MDN module, has been proposed for rapid earthquake source parameter estimation. The graph module with both GAT and maxaggregation branches can learn to attend to relevant information from different stations and nodes, and thereby better capture the spatial dependencies. Besides, the graph module provides the ability to estimate seismic source parameters under a flexible set of seismic or HR-GNSS stations. The MDN module's capability of capturing the multimodality and providing probabilistic estimates has further enhanced the model's overall performance and allows for realistic uncertainty evaluation. The results of synthetic tests showed that our model outperformed benchmark models in both deterministic and probabilistic senses. The proposed model was also applied to determine the source parameters of the five events with *M* > 5 in the Ridgecrest earthquake sequence and three additional representative earthquakes worldwide. Results in conformity with the published solutions are obtained, demonstrating its effectiveness in real-world cases. Overall, our proposed model has showcased substantial potential for rapid and accurate seismic source parameter estimation for moderate-tolarge earthquakes.

#### REFERENCES

- <span id="page-14-0"></span>[\[1\] K](#page-0-0). Thakoor, J. Andrews, E. Hauksson, and T. Heaton, "From earthquake source parameters to ground-motion warnings near you: The ShakeAlert earthquake information to ground-motion (eqInfo2GM) method," *Seismolog. Res. Lett.*, vol. 90, no. 3, pp. 1243–1257, May 2019.
- <span id="page-14-1"></span>[\[2\] L](#page-0-1). Yi, C. Xu, Y. Wen, X. Zhang, and G. Jiang, "Rupture process of the 2016 *M*<sup>w</sup> 7.8 Ecuador earthquake from joint inversion of InSAR data and teleseismic P waveforms," *Tectonophysics*, vol. 722, pp. 163–174, Jan. 2018.
- <span id="page-14-2"></span>[\[3\] W](#page-0-2). D. Barnhart, G. P. Hayes, and R. D. Gold, "The July 2019 Ridgecrest, California, earthquake sequence: Kinematics of slip and stressing in cross-fault ruptures," *Geophys. Res. Lett.*, vol. 46, no. 21, pp. 11859–11867, Nov. 2019.
- <span id="page-14-3"></span>[\[4\] Z](#page-0-3). E. Ross et al., "Hierarchical interlocked orthogonal faulting in the 2019 Ridgecrest earthquake sequence," *Science*, vol. 366, no. 6463, pp. 346–351, Oct. 2019.
- <span id="page-14-4"></span>[\[5\] S](#page-0-4). Wang et al., "Three Mw ≥ 4.7 earthquakes within the Changning (China) shale gas field ruptured shallow faults intersecting with hydraulic fracturing wells," *J. Geophys. Res., Solid Earth*, vol. 127, no. 2, Feb. 2022, Art. no. e2021JB022946.
- <span id="page-14-5"></span>[\[6\] S](#page-0-5). Toda and R. S. Stein, "Long- and short-term stress interaction of the 2019 Ridgecrest sequence and Coulomb-based earthquake forecasts," *Bull. Seismolog. Soc. Amer.*, vol. 110, no. 4, pp. 1765–1780, Aug. 2020.
- <span id="page-14-6"></span>[\[7\] S](#page-0-6). Sheng and L. Meng, "Stress field variation during the 2019 Ridgecrest earthquake sequence," *Geophys. Res. Lett.*, vol. 47, no. 15, Aug. 2020, Art. no. e2020GL087722.
- <span id="page-14-7"></span>[\[8\] F](#page-0-7). Grigoli, L. Scarabello, M. Böse, B. Weber, S. Wiemer, and J. F. Clinton, "Pick- and waveform-based techniques for real-time detection of induced seismicity," *Geophys. J. Int.*, vol. 213, no. 2, pp. 868–884, May 2018.
- <span id="page-14-8"></span>[\[9\] J](#page-0-8). L. Hardebeck, "A new method for determining first-motion focal mechanisms," *Bull. Seismolog. Soc. Amer.*, vol. 92, no. 6, pp. 2264–2276, Aug. 2002.
- <span id="page-14-9"></span>[\[10\]](#page-0-9) J. L. Hardebeck, "Using S/P amplitude ratios to constrain the focal mechanisms of small earthquakes," *Bull. Seismolog. Soc. Amer.*, vol. 93, no. 6, pp. 2434–2444, Dec. 2003.

- <span id="page-14-10"></span>[\[11\]](#page-0-10) C. Larmat, J. Montagner, M. Fink, Y. Capdeville, A. Tourin, and E. Clévédé, "Time-reversal imaging of seismic sources and application to the great Sumatra earthquake," *Geophys. Res. Lett.*, vol. 33, no. 19, pp. 1–12, Oct. 2006.
- <span id="page-14-11"></span>[\[12\]](#page-0-11) A. M. Dziewonski, T. Chou, and J. H. Woodhouse, "Determination of earthquake source parameters from waveform data for studies of global and regional seismicity," *J. Geophys. Res., Solid Earth*, vol. 86, no. B4, pp. 2825–2852, Apr. 1981.
- <span id="page-14-12"></span>[\[13\]](#page-0-12) L. Zhu and D. V. Helmberger, "Advancement in source estimation techniques using broadband regional seismograms," *Bull. Seismolog. Soc. Amer.*, vol. 86, no. 5, pp. 1634–1641, Oct. 1996.
- <span id="page-14-13"></span>[\[14\]](#page-0-13) S. C. Stähler and K. Sigloch, "Fully probabilistic seismic source inversion—Part 1: Efficient parameterisation," *Solid Earth*, vol. 5, no. 2, pp. 1055–1069, Nov. 2014.
- <span id="page-14-14"></span>[\[15\]](#page-1-1) K. J. Bergen, P. A. Johnson, M. V. de Hoop, and G. C. Beroza, "Machine learning for data-driven discovery in solid Earth geoscience," *Science*, vol. 363, no. 6433, Mar. 2019, Art. no. eaau0323.
- <span id="page-14-15"></span>[\[16\]](#page-1-2) S. M. Mousavi and G. C. Beroza, "Deep-learning seismology," *Science*, vol. 377, no. 6607, Aug. 2022, Art. no. eabm4470.
- <span id="page-14-16"></span>[\[17\]](#page-1-3) S. M. Mousavi, W. Zhu, Y. Sheng, and G. C. Beroza, "CRED: A deep residual network of convolutional and recurrent units for earthquake signal detection," *Sci. Rep.*, vol. 9, no. 1, p. 10267, Jul. 2019.
- <span id="page-14-17"></span>[\[18\]](#page-1-4) O. M. Saad et al., "SCALODEEP: A highly generalized deep learning framework for real-time earthquake detection," *J. Geophys. Res., Solid Earth*, vol. 126, no. 4, Apr. 2021, Art. no. e2020JB021473.
- <span id="page-14-18"></span>[\[19\]](#page-1-5) W. Zhu and G. C. Beroza, "PhaseNet: A deep-neural-network-based seismic arrival time picking method," *Geophys. J. Int.*, vol. 216, pp. 261–273, Oct. 2018.
- <span id="page-14-19"></span>[\[20\]](#page-1-6) S. M. Mousavi, W. L. Ellsworth, W. Zhu, L. Y. Chuang, and G. C. Beroza, "Earthquake transformer—An attentive deep-learning model for simultaneous earthquake detection and phase picking," *Nature Commun.*, vol. 11, no. 1, p. 3952, Aug. 2020.
- <span id="page-14-20"></span>[\[21\]](#page-1-7) O. M. Saad and Y. Chen, "Earthquake detection and P-Wave arrival time picking using capsule neural network," *IEEE Trans. Geosci. Remote Sens.*, vol. 59, no. 7, pp. 6234–6243, Jul. 2021.
- <span id="page-14-21"></span>[\[22\]](#page-1-8) W.-Y. Liao, E.-J. Lee, D.-Y. Chen, P. Chen, D. Mu, and Y.-M. Wu, "RED-PAN: Real-time earthquake detection and phase-picking with multitask attention network," *IEEE Trans. Geosci. Remote Sens.*, vol. 60, 2022, Art. no. 2900111.
- <span id="page-14-22"></span>[\[23\]](#page-1-9) T. Perol, M. Gharbi, and M. Denolle, "Convolutional neural network for earthquake detection and location," *Sci. Adv.*, vol. 4, no. 2, Feb. 2018, Art. no. e1700578.
- <span id="page-14-23"></span>[\[24\]](#page-1-10) M. Kriegerowski, G. M. Petersen, H. Vasyura-Bathke, and M. Ohrnberger, "A deep convolutional neural network for localization of clustered earthquakes based on multistation full waveforms," *Seismolog. Res. Lett.*, vol. 90, no. 2A, pp. 510–516, Mar. 2019.
- <span id="page-14-24"></span>[\[25\]](#page-1-11) X. Zhang, J. Zhang, C. Yuan, S. Liu, Z. Chen, and W. Li, "Locating induced earthquakes with a network of seismic stations in Oklahoma via a deep learning method," *Sci. Rep.*, vol. 10, no. 1, p. 1941, Feb. 2020.
- <span id="page-14-25"></span>[\[26\]](#page-1-12) M. P. A. van den Ende and J. Ampuero, "Automated seismic source characterization using deep graph neural networks," *Geophys. Res. Lett.*, vol. 47, no. 17, Sep. 2020, Art. no. e2020GL088690.
- <span id="page-14-26"></span>[\[27\]](#page-1-13) S. M. Mousavi and G. C. Beroza, "Bayesian-deep-learning estimation of earthquake location from single-station observations," *IEEE Trans. Geosci. Remote Sens.*, vol. 58, no. 11, pp. 8211–8224, Nov. 2020.
- <span id="page-14-27"></span>[\[28\]](#page-1-14) X. Zhang, M. Zhang, and X. Tian, "Real-time earthquake early warning with deep learning: Application to the 2016 M 6.0 Central Apennines, Italy earthquake," *Geophys. Res. Lett.*, vol. 48, no. 5, Mar. 2021, Art. no. 2020GL089394.
- <span id="page-14-28"></span>[\[29\]](#page-1-15) D. Sugiyama, S. Tsuboi, and Y. Yukutake, "Application of deep learningbased neural networks using theoretical seismograms as training data for locating earthquakes in the Hakone volcanic region, Japan," *Earth, Planets Space*, vol. 73, no. 1, p. 135, Dec. 2021.
- <span id="page-14-29"></span>[\[30\]](#page-1-16) J. Münchmeyer, D. Bindi, U. Leser, and F. Tilmann, "Earthquake magnitude and location estimation from real time seismic waveforms with a transformer network," *Geophys. J. Int.*, vol. 226, no. 2, pp. 1086–1104, Mar. 2021.
- <span id="page-14-30"></span>[\[31\]](#page-1-17) X. Zhang, W. Reichard-Flynn, M. Zhang, M. Hirn, and Y. Lin, "Spatiotemporal graph convolutional networks for earthquake source characterization," *J. Geophys. Res., Solid Earth*, vol. 127, no. 11, Nov. 2022, Art. no. e2022JB024401.
- <span id="page-14-31"></span>[\[32\]](#page-1-18) S. M. Mousavi and G. C. Beroza, "A machine-learning approach for earthquake magnitude estimation," *Geophys. Res. Lett.*, vol. 47, no. 1, Jan. 2020, Art. no. e2019GL085976.

- <span id="page-15-0"></span>[\[33\]](#page-1-19) W. Kuang, C. Yuan, and J. Zhang, "Network-based earthquake magnitude determination via deep learning," *Seismolog. Res. Lett.*, vol. 92, no. 4, pp. 2245–2254, Jul. 2021.
- <span id="page-15-1"></span>[\[34\]](#page-1-20) O. M. Saad, Y. Chen, A. Savvaidis, S. Fomel, and Y. Chen, "Realtime earthquake detection and magnitude estimation using vision transformer," *J. Geophys. Res., Solid Earth*, vol. 127, no. 5, May 2022, Art. no. e2021JB023657.
- <span id="page-15-2"></span>[\[35\]](#page-1-21) W. Kuang, C. Yuan, and J. Zhang, "Real-time determination of earthquake focal mechanism via deep learning," *Nature Commun.*, vol. 12, no. 1, p. 1432, Mar. 2021.
- <span id="page-15-3"></span>[\[36\]](#page-1-22) A. Steinberg, H. Vasyura-Bathke, P. Gaebler, M. Ohrnberger, and L. Ceranna, "Estimation of seismic moment tensors using variational inference machine learning," *J. Geophys. Res., Solid Earth*, vol. 126, no. 10, Oct. 2021, Art. no. e2021JB022685.
- <span id="page-15-4"></span>[\[37\]](#page-1-23) N. Nooshiri et al., "A multibranch, multitarget neural network for rapid point-source inversion in a microseismic environment: Examples from the Hengill geothermal field, Iceland," *Geophys. J. Int.*, vol. 229, no. 1, pp. 999–1016, Oct. 2021.
- <span id="page-15-5"></span>[\[38\]](#page-1-24) P. Käufl, A. P. Valentine, T. B. O'Toole, and J. Trampert, "A framework for fast probabilistic centroid-moment-tensor determination—Inversion of regional static displacement measurements," *Geophys. J. Int.*, vol. 196, no. 3, pp. 1676–1693, Dec. 2013.
- <span id="page-15-6"></span>[\[39\]](#page-1-25) P. Käufl, A. Valentine, R. de Wit, and J. Trampert, "Robust and fast probabilistic source parameter estimation from near-field displacement waveforms using pattern recognition," *Bull. Seismolog. Soc. Amer.*, vol. 105, no. 4, pp. 2299–2312, Aug. 2015.
- <span id="page-15-7"></span>[\[40\]](#page-1-26) P. Käufl, A. P. Valentine, and J. Trampert, "Probabilistic point source inversion of strong-motion data in 3-D media using pattern recognition: A case study for the 2008 *M*<sup>w</sup> 5.4 Chino Hills earthquake," *Geophys. Res. Lett.*, vol. 43, no. 16, pp. 8492–8498, Aug. 2016.
- <span id="page-15-8"></span>[\[41\]](#page-1-27) P. Käufl, A. P. Valentine, R. W. de Wit, and J. Trampert, "Solving probabilistic inverse problems rapidly with prior samples," *Geophys. J. Int.*, vol. 205, no. 3, pp. 1710–1728, Feb. 2016.
- <span id="page-15-9"></span>[\[42\]](#page-1-28) T.-L. Chin, K.-Y. Chen, D.-Y. Chen, and T.-H. Wang, "An attentionbased hypocenter estimator for earthquake localization," *IEEE Trans. Geosci. Remote Sens.*, vol. 60, 2022, Art. no. 5905510.
- <span id="page-15-10"></span>[\[43\]](#page-1-29) Z. Wu, S. Pan, F. Chen, G. Long, C. Zhang, and P. S. Yu, "A comprehensive survey on graph neural networks," *IEEE Trans. Neural Netw. Learn. Syst.*, vol. 32, no. 1, pp. 4–24, Jan. 2021.
- <span id="page-15-11"></span>[\[44\]](#page-1-30) G. Costantino et al., "Seismic source characterization from GNSS data using deep learning," *J. Geophys. Res., Solid Earth*, vol. 128, no. 4, Apr. 2023, Art. no. e2022JB024930.
- <span id="page-15-12"></span>[\[45\]](#page-2-3) M. Abdar et al., "A review of uncertainty quantification in deep learning: Techniques, applications and challenges," *Inf. Fusion*, vol. 76, pp. 243–297, Dec. 2021.
- <span id="page-15-13"></span>[\[46\]](#page-3-1) S. Heimann et al., "A Python framework for efficient use of precomputed green's functions in seismological and other physical forward and inverse source problems," *Solid Earth*, vol. 10, no. 6, pp. 1921–1935, Nov. 2019.
- <span id="page-15-14"></span>[\[47\]](#page-3-2) R. Wang, "A simple orthonormalization method for stable and efficient computation of green's functions," *Bull. Seismolog. Soc. Amer.*, vol. 89, no. 3, pp. 733–741, Jun. 1999.
- <span id="page-15-15"></span>[\[48\]](#page-3-3) D. Melgar, B. W. Crowell, T. I. Melbourne, W. Szeliga, M. Santillan, and C. Scrivner, "Noise characteristics of operational real-time highrate GNSS positions in a large aperture network," *J. Geophys. Res., Solid Earth*, vol. 125, no. 7, Jul. 2020, Art. no. e2019JB019197.
- <span id="page-15-16"></span>[\[49\]](#page-3-4) J. R. Peterson, "Observations and modeling of seismic background noise," U.S. Geol. Surv., Reston, VA, USA, Tech. Rep., 93-322, 1993. [Online]. Available: http://pubs.er.usgs.gov/publication/ofr93322
- <span id="page-15-17"></span>[\[50\]](#page-4-1) P. Velickovi ˇ c, G. Cucurull, A. Casanova, A. Romero, P. Liò, and ´ Y. Bengio, "Graph attention networks," 2017, *arXiv:1710.10903*.
- <span id="page-15-18"></span>[\[51\]](#page-4-2) T. N. Kipf and M. Welling, "Semi-supervised classification with graph convolutional networks," in *Proc. 5th Int. Conf. Learn. Represent.*, 2017, pp. 1–14.
- <span id="page-15-19"></span>[\[52\]](#page-4-3) W. Hamilton, Z. Ying, and J. Leskovec, "Inductive representation learning on large graphs," in *Proc. Adv. Neural Inf. Process. Syst.*, vol. 30, 2017, pp. 1–12.
- <span id="page-15-20"></span>[\[53\]](#page-5-0) C. M. Bishop, "Mixture density networks," Aston Univ., Birmingham, U.K., Tech. Rep. NCRG 4288, 1994. [Online]. Available: http:// publications.aston.ac.uk/id/eprint/373
- <span id="page-15-21"></span>[\[54\]](#page-7-3) D. E. Goldberg et al., "Complex rupture of an immature fault zone: A simultaneous kinematic model of the 2019 Ridgecrest, CA earthquakes," *Geophys. Res. Lett.*, vol. 47, no. 3, Feb. 2020, Art. no. e2019GL086382.

- <span id="page-15-22"></span>[\[55\]](#page-9-3) Y. Y. Kagan, "3-D rotation of double-couple earthquake sources," *Geophys. J. Int.*, vol. 106, no. 3, pp. 709–716, Sep. 1991.
- <span id="page-15-23"></span>[\[56\]](#page-10-2) H. Huang, L. Meng, R. Bürgmann, W. Wang, and K. Wang, "Spatiotemporal foreshock evolution of the 2019 M 6.4 and M 7.1 Ridgecrest, California earthquakes," *Earth Planet. Sci. Lett.*, vol. 551, Dec. 2020, Art. no. 116582.
- <span id="page-15-24"></span>[\[57\]](#page-10-3) D. R. Shelly, "A high-resolution seismic catalog for the initial 2019 Ridgecrest earthquake sequence: Foreshocks, aftershocks, and faulting complexity," *Seismolog. Res. Lett.*, vol. 91, no. 4, pp. 1971–1978, Jul. 2020.
- <span id="page-15-25"></span>[\[58\]](#page-10-4) J. Fang, C. Xu, J. Zang, Y. Wen, C. Song, and Y. Li, "Application of high-rate GPS for earthquake rapid response and modelling: A case in the 2019 *M*<sup>w</sup> 7.1 Ridgecrest earthquake," *Geophys. J. Int.*, vol. 222, no. 1, pp. 1923–1935, Mar. 2020.
- <span id="page-15-26"></span>[\[59\]](#page-12-3) Y. Bock and D. Melgar, "Physical applications of GPS geodesy: A review," *Rep. Prog. Phys.*, vol. 79, no. 10, 2016, Art. no. 106801.
- <span id="page-15-27"></span>[\[60\]](#page-12-4) D. Melgar, Y. Bock, and B. W. Crowell, "Real-time centroid moment tensor determination for large earthquakes from local and regional displacement records," *Geophys. J. Int.*, vol. 188, no. 2, pp. 703–718, Feb. 2012.
- <span id="page-15-28"></span>[\[61\]](#page-12-5) J. Zang, C. Xu, Y. Wen, X. Wang, and K. He, "Rapid earthquake source description using variometric-derived GPS displacements toward application to the 2019 *M*<sup>w</sup> 7.1 Ridgecrest earthquake," *Seismolog. Res. Lett.*, vol. 93, no. 1, pp. 56–67, Jan. 2022.
- <span id="page-15-29"></span>[\[62\]](#page-13-1) H. Vasyura-Bathke et al., "The Bayesian earthquake analysis tool," *Seismolog. Res. Lett.*, vol. 91, no. 2A, pp. 1003–1018, Mar. 2020.

![](_page_15_Picture_32.jpeg)

Xuekai Lin received the B.S. degree in geophysics with a minor in computer science and technology and the M.S. degree in solid geophysics from Wuhan University, Wuhan, China, in 2019 and 2022, respectively, where he is currently pursuing the Ph.D. degree in geodesy and surveying engineering.

His research interests include the application of deep learning in earthquake seismology and tectonic geodesy.

![](_page_15_Picture_35.jpeg)

Caijun Xu received the B.S., M.S., and Ph.D. degrees from the Wuhan Technical University of Surveying and Mapping (now Wuhan University), Wuhan, China, in 1985, 1988, and 1994, respectively.

Since 1996, he has been a Professor with the School of Geodesy and Geomatics, Wuhan University. His main research interests comprise satellite geodesy, geophysical geodesy, and machine learning.

![](_page_15_Picture_38.jpeg)

Guoyan Jiang received the B.S. degree in geomatics engineering and the M.S. degree in geological engineering from Nanjing Tech University, Nanjing, China, in 2006 and 2009, respectively, and the Ph.D. degree in geodesy and geomatics engineering from Wuhan University, Wuhan, China, in 2013.

Since 2020, he has been a Distinguished Research Fellow (Research Professor) with the School of Geodesy and Geomatics, Wuhan University. His research interests include geodetic monitoring and geomechanical modeling for induced seismicity,

software development of tectonic geodesy applications, and tectonic geodesy (earthquake-cycle deformation) and crustal dynamics.

![](_page_15_Picture_42.jpeg)

Jianfei Zang received the Ph.D. degree in geodesy from Wuhan University, Wuhan, China, in 2021.

He is currently a Lecturer with the China University of Petroleum (East China), Qingdao, China. The focus of his current research lies in the realtime Global Navigation Satellite System (GNSS) positioning and seismology.