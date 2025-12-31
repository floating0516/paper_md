# **Geophysical Journal International**

Royal Astronomical Society

<span id="page-0-0"></span>Geophys. J. Int. (2024) 238, 91–108 Advance Access publication 2024 April 16 GJI Seismology https://doi.org/10.1093/gji/ggae140

# Simultaneous magnitude and slip distribution characterization from high-rate GNSS using deep learning: case studies of the 2021 $M_{\rm w}$ 7.4 Maduo and 2023 Turkey doublet events

Wenfeng Cui<sup>®</sup>, <sup>1</sup> Kejie Chen, <sup>1,2</sup> Guoguang Wei, <sup>1,3</sup> Mingzhe Lyu<sup>1,4,\*</sup> and Feng Zhu<sup>1</sup>

Accepted 2024 April 12. Received 2024 January 31; in original form 2023 October 9

#### SUMMARY

Rapid and accurate characterization of earthquake sources is crucial for mitigating seismic hazards. In this study, based on 18 000 scenario ruptures ranging from  $M_{\rm w}$  6.4 to  $M_{\rm w}$  8.3 and corresponding synthetic high-rate Global Navigation Satellite System (HR-GNSS) waveforms, we developed a multibranch neural network framework, the continental large earthquake agile response (CLEAR), to simultaneously determine the magnitude and slip distributions. We apply CLEAR to recent large strike-slip events, including the 2021  $M_{\rm w}$  7.4 Maduo earthquake and the 2023  $M_{\rm w}$  7.8 and  $M_{\rm w}$  7.6 Turkey doublet. The model generally estimates the magnitudes successfully at 32 s with errors of less than 0.15, and predicts the slip distributions acceptably at 64 s, requiring only approximately 30 ms on a single CPU (Central Processing Unit). With optimal azimuthal coverage of stations, the system is relatively robust to the number of stations and the time length of the received data.

**Key words:** Large Earthquake; Deeping Learning; HR-GNSS.

#### 1 INTRODUCTION

Rapid and accurate source characterization is of great importance for resultant hazard mitigation (Kanamori *et al.* 1997; Kanamori 2005). To this regard, earthquake early warning (EEW) systems, which aim to estimate earthquake parameters and deliver public alerts seconds after the earthquake nucleation, have been constructed worldwide over the past decades (Allen & Melgar 2019). For example, the ShakeAlert for the West Coast of the United States initialized since 2006 (Given *et al.* 2014), leveraging the first few seconds of waveforms recorded both by seismic and high-rate Global Navigation Satellite System (HR-GNSS) stations to locate epicentre, calculate magnitude and invert slip distribution (Murray *et al.* 2018), performed reasonably well and demonstrated its effectiveness during the 2019 Ridgecrest sequence (Chung *et al.* 2020).

Recent years have also witnessed a spurt in the adoption of artificial intelligence (Mousavi & Beroza 2022), particularly deep learning (DL; LeCun *et al.* 2015), among the seismological community to improve the performance of EEW. For example, a series

of DL algorithms have been proposed for earthquake signal detection and discrimination (Meier *et al.* 2019; Zhao *et al.* 2019), phase picking (Zhu & Beroza 2019; Mousavi *et al.* 2020), epicentre location (Perol *et al.* 2018; Zhang *et al.* 2020, 2021), first-motion polarity determination (Ross *et al.* 2018; Zhao *et al.* 2023), focal mechanism determination (Kuang *et al.* 2021; Cheng *et al.* 2023) and magnitude estimation (Mousavi & Beroza 2020b; B.H. Lin *et al.* 2021; Zhu *et al.* 2021). Compared with traditional methods, these approaches have significantly improved the efficiency and accuracy of earthquake source characterization (Kong *et al.* 2019).

However, most of the existing DL algorithms are restricted to small and moderate earthquakes, mainly due to the relatively low frequency of destructive large ( $M \ge 7$ ) earthquakes (Taroni *et al.* 2023). To compensate for sample rarity, a possible alternative approach relies on large-earthquake synthetics following established earthquake mechanisms (Frankel *et al.* 2018; Pitarka *et al.* 2020). It should also be noted that waveforms recorded by seismometers can clip during large earthquakes (Zhang *et al.* 2016), whereas strong motion sensors may drift and suffer from baseline deviation (Boore & Bommer 2005), further hindering accurate source characterization using DL. Fortunately, the HR-GNSS data, which measure crustal deformation unsaturated with non-cumulative error, can overcome seismic senor limitations and have emerged as a promising complementary tool for monitoring large earthquakes

<sup>&</sup>lt;sup>1</sup>Department of Earth and Space Sciences, Southern University of Science and Technology, Shenzhen 518055, China, E-mail: chenkj@sustech.edu.cn

<sup>&</sup>lt;sup>2</sup> Guangdong Provincial Key Laboratory of Geophysical High-resolution Imaging Technology, Southern University of Science and Technology, Shenzhen 518055, China

<sup>&</sup>lt;sup>3</sup>Institute of Geophysics, Department of Earth Sciences, ETH Zürich, Zürich 8092, Switzerland

<sup>&</sup>lt;sup>4</sup>Asian School of the Environment, Nanyang Technological University, Singapore 639798, Singapore

<sup>\*</sup>Now at: Earth Observatory of Singapore, Nanyang Technological University, Singapore.

<span id="page-1-0"></span>over the past years (Grapenthin *et al.* [2014;](#page-16-0) K. Chen *et al.* [2018;](#page-16-0) Murray *et al.* [2018;](#page-17-0) Wei *et al.* [2022\)](#page-17-0).

The concept of using DL for the characterization of large earthquakes based on GNSS data was recently tested in a pioneering study by J.T. Lin *et al.* [\(2021\)](#page-16-0). Using more than six million *M*<sup>w</sup> 7.5+ synthetic large earthquakes in the Chilean subduction zone, they first constructed a DL model and demonstrated its advantage over similar algorithms for magnitude estimation using five historical megathrusts. While magnitude provides vital first-order information to guide earthquake risk assessment, the source is implicitly assumed as a point and thus fails to detail the rupture asperities that account for localized strong shaking (Selvadurai & Glaser [2017\)](#page-17-0), which is the case for large continental strike-slip events that usually rupture hundreds of kilometres with several asperities. Furthermore, the fault geometry in their study was predefined as Slab2.0 (Hayes *et al.* [2018\)](#page-16-0) and complexities such as splaying and blind faults were not considered.

In thisstudy, we first conduct rupture simulations on well-mapped continental strike-slip faults where large events have recently occurred, and we then present a multibranch neural network model that attempts to simultaneously determine earthquake magnitude and slip distribution using HR-GNSS. The model was first trained with the synthetic data sets and then its effectiveness was verified by applying it to the 2021 *M*<sup>w</sup> 7.4 Maduo earthquake and the 2023 *M*<sup>w</sup> 7.8 and *M*<sup>w</sup> 7.6 Turkey doublet. Overall, our results demonstrate the feasibility of this approach for characterizing the magnitude and slip distribution of large strike-slip earthquake scenarios.

# **2 DATA AND METHODS**

# **2.1 Earthquake ruptures and waveforms synthesizing**

The 2021 *M*<sup>w</sup> 7.4 Maduo earthquake is the largest event in China since the 2008 *M*<sup>w</sup> 7.9 Wenchuan earthquake. It occurred on the Jiangcuo Fault in the Qinghai Province and was recorded by over a dozen GNSS stations (Chen *et al.* [2022\)](#page-16-0). First, we determined our study area and selected the eastern portion of the Jiangcuo Fault because of the sparseness of stations in the west (Fig. [1\)](#page-2-0). The strike followed a trace in the fault database (Deng [2003\)](#page-16-0). We assumed a unified dip angle of 80◦ and set the depth to 30 km (Blaser *et al.* [2010\)](#page-16-0), which is approximately 400 km long. We then discretized the entire fault into 1500 (100 along strike × 15 along dip) rectangular subfaults.

Note that moment magnitude scale (*M*w) is based on the total moment release of the earthquake, which overcomes the inherent limitations of magnitude saturation associated with the Richter scale (Hanks & Kanamori [1979\)](#page-16-0), and therefore we adopted *M*<sup>w</sup> in this study. To build a database for DL training, we synthesize earthquakes with the magnitudes from *M*<sup>w</sup> 6.6 to 8.3 with an interval of 0.1 using Mudpy fakequakes module [\(https://github.com/](https://github.com/dmelgarm/Mudpy) dmelgarm/Mudpy) that follows Karhunen–Loeve (KL) expansion (LeVeque *et al.* [2016;](#page-16-0) Melgar *et al.* [2016\)](#page-17-0). To determine the length *L* and width *W* of each fault rupture, we assumed scaling laws based on lognormal distributions with standard deviations derived from ruptures in western mainland China (Cheng *et al.* [2020\)](#page-16-0):

$$\log(L) \sim N(-2.45 + 0.61 M_{\rm w}, \sigma_L),$$
 (1)

$$\log(W) \sim N (0.81 + 0.06M_{\text{w}}, \sigma_W).$$
 (2)

We then randomly selected a subfault at the typical seismogenic depth of 7–15 km as the hypocentre, generated a stochastic slip distribution and defined the kinematic properties. Additional details about the stochastic slip pattern are provided in Supporting Information Text [S1.](https://academic.oup.com/gji/article-lookup/doi/10.1093/gji/ggae140#supplementary-data) To ensure the authenticity of our synthetic ruptures, additional constraints were implemented to prevent a larger slip at the fault boundary and the maximum peak-slip limit was set to 20 m, the empirical upper limit of slip for strike-slip events. Exact magnitudes allowed for a small perturbation (Fig. [2\)](#page-2-0) to obtain a wider but reasonable range and reflect a sufficient variety of sources.

Finally, we used Green's function to synthesize a 1 Hz GNSS time-series for a duration of 128 s at our chosen 20 nearby GNSS stations within approximately 250 km of our fault (Fig. [1\)](#page-2-0). In total, 18 000 ruptures and their resulting GNSS records were generated. Fig. [3](#page-3-0) shows an example rupture scenario of an *M*<sup>w</sup> 7.9 earthquake with the resulting HR-GNSS displacement waveforms.

Note that GNSS observations are subjected to mm to cm noises (Geng *et al.* [2018\)](#page-16-0). To make the synthetic displacement waveforms more realistic, we added random noise to each time-series using the empirical real-time HR-GNSS noise model proposed by Melgar *et al.* [\(2020;](#page-17-0) Fig. [4\)](#page-4-0). As the GNSS precise positioning algorithms keep rapidly advancing, here we do not take the GNSS observation outliers into account. Moreover, in practice, not all selected stations can be triggered, work properly or are available, resulting in missing records. In this case, part of the stations were removed to simulate data issues of possible station failures or incompleteness. We randomly removed certain station records by setting their displacement time-series to zero, leaving at least four triggered stations located within 3◦ of the hypocentres, and ensuring a minimum of three stations within 1.5◦ of the sources. This is because if the magnitude is not sufficiently large and all stations are too far away, almost all zero series cannot contain enough information to obtain either the magnitude or slip distribution.

The 18 000 synthetic rupture scenarios were divided into 70 per cent training, 20 per cent validation and 10 per cent testing data sets (Supporting Information Fig. [S1\)](https://academic.oup.com/gji/article-lookup/doi/10.1093/gji/ggae140#supplementary-data). By introducing the realistic noise and station outages described above, we increased the authenticity and diversity of our synthetic data. The training/validation/testing data are augmented to 32 768/8192/4096 from the original data sets, which means that there are approximately four different station recordings with noise for each scenario.

#### **2.2 Deep learning model**

We designed a three-branch network called the continental large earthquake agile response (CLEAR; Fig. [5\)](#page-5-0). In practical applications, all branches share the same input, which is the threecomponent HR-GNSS time-series for all stations. Considering the different earthquake durations and updating predictions based on obtaining more information over time, we set the input time lengths to 32, 64 and 128 s. The input shapes of the branches are 32/64/128 (time steps) × 20 (number ofstations) × 3 (number of components).

Our neural network is a fully convolutional network consisting of one time-dependent encoder and three separate decoders and is almost entirely based on convolutional layers without any fully connected (dense) layers, which reduces the number of model parameters and improves computational efficiency (Long *et al.* [2015;](#page-16-0) Ronneberger *et al.* [2015;](#page-17-0) L.C. Chen *et al.* [2018\)](#page-16-0). The encoder is generally composed of five groups of resident convolutional layers, consisting of a Conv2D layer (LeCun *et al.* [1989\)](#page-16-0), batch normalization layer (Ioffe & Szegedy [2015\)](#page-16-0) and MaxPooling layer (Zhou & Chellappa [1988\)](#page-17-0), to downsample the input data from a size of 32 × 20 × 3 to 1 × 1 × 128 to obtain compressed high-level abstract features. Two optional groups of convolutional layers were

<span id="page-2-0"></span>![](_page_2_Figure_3.jpeg)

**Figure 1.** Tectonic setting map of the study area. The brown lines indicate the known faults and the black line represents our selected fault from the eastern part of the Jiangcuo Fault. The triangles indicate the 20 GNSS stations within about 250 km, 12 of which are used for a real case study in Section [3.2.](#page-7-0) The inset map indicates the panorama of Qinghai Province.

![](_page_2_Figure_5.jpeg)

**Figure 2.** Source parameters of the 18 000 synthetic scenarios. Including the length and width distributions, the target magnitudes and the mean, maximum and standard deviation of slips and rise times.

<span id="page-3-0"></span>![](_page_3_Figure_3.jpeg)

**Figure 3.** An example rupture scenario and its resulting HR-GNSS displacement waveforms. (a) Slip distribution of the rupture of a synthetic *M*<sup>w</sup> 7.9 earthquake. Blue star indicates the hypocentre. (b) Simulated resulting of three components of the HR-GNSS time-series.

used for time lengths of 64 and 128, using one or both of them. The decoder then maps the representation onto the target output. The three decoders have nearly the same structure, with ten groups of convolutional layers consisting of a Conv2D layer and a Batch-Normalization layer, four of which contain an UpSampling layer (Zeiler & Fergus [2014\)](#page-17-0) to resize the outputs to the same shape as our labels. To mitigate overfitting, the normalization of Dropout layers (Srivastava *et al.* [2014\)](#page-17-0) is carried out before the last layers.

For the magnitude estimation, instead of directly predicting the exact values, we label the magnitude a 1-D Gaussian distribution probability projected as follows:

$$p(M_{\rm w}) = \exp\left[-(M_{\rm w} - M_{\rm w0})^2/r\right], \ M_{\rm w} \in R_{M_{\rm w}},$$
 (3)

where *M*w0 is the true earthquake magnitude, *r* is the radius of the Gaussian distribution probability function and *RM*<sup>w</sup> represents the magnitude range. The radius parameter was set to 0.04, that is 0.2 magnitude. Thus, the output shape of the magnitude is 1 × 128 × 1. This precise definition of the training labels significantly aids in achieving convergence during the network training process (Zhang *et al.* [2020;](#page-17-0) Kuang *et al.* [2021\)](#page-16-0). The predicted magnitude was determined by obtaining the peak value of the Gaussian distribution probability.

For slip distribution, which is a far more complex and difficult task, we analogize it to a two-stage object detection problem in the field of computer vision (Girshick *et al.* [2014;](#page-16-0) Girshick [2015;](#page-16-0) Ren *et al.* [2015\)](#page-17-0). The other two decoders were used to predict the rupture range and slip distribution normalized by the maximum slip limit (i.e. 20 m). One branch performs semantic segmentation on the entire discretized fault and divides it into a ruptured part (foreground) and an unruptured part (background) by analogy with the binary classification problem to determine the rupture ranges with an output shape of 15 × 100 × 2. The other branch predicts the slip distributions of the ruptures, interpolated and uniformly scaled to 15 × 100 × 1, the same size as the entire discretized fault, to ensure a consistent shape of the output for model training because the size of each rupture is generally different. To obtain these two types of labels, we first label the entire fault by one-hot encoding: the pixels with a slip equal to zero are Class 0, and the pixels with a slip greater than zero are Class 1, so as to obtain the label of the rupture range. We then extracted the ruptured part, that is, the part belonging to Class 1, and enlarged it to the specified size by bilinear interpolation to obtain the label of the slip distribution with the same size. The interpolation, scaling, and restoration processes of an image will inevitably result in image degradation. Fortunately, the errors generated by the image magnification-restoration transformation were relatively small and acceptable (Fig. [6\)](#page-6-0).

Multitask learning involves tasks with varying complexity levels. To achieve more robust and efficient learning across multiple tasks, we implemented a strategy called staged fine-tuning (Kendall *et al.* [2018\)](#page-16-0). We trained the network as a whole for 100 epochs with a learning rate of 10−5, and subsequently, the model transitioned into a fine-tuning phase where each task-specific branch was trained individually for 50 epochs with their appropriate learning rates while keeping the shared encoder layers frozen (see Supporting Information Fig. [S2\)](https://academic.oup.com/gji/article-lookup/doi/10.1093/gji/ggae140#supplementary-data). This approach can promote knowledge transfer, alleviate catastrophic forgetting, and enhance model adaptability across diverse tasks, which improves the convergence speed and overall performance, especially when data are limited or when tasks have some degree of relatedness. All branches are trained with the batch size of 64, the Leaky ReLu (Maas *et al.* [2013\)](#page-17-0) activation with the slope parameter α=0.1 in the hidden layers, the initializer of a He uniform method (He *et al.* [2015\)](#page-16-0), and the optimizer of

<span id="page-4-0"></span>![](_page_4_Figure_3.jpeg)

**Figure 4.** Synthetic HR GNSS waveforms. (a) Pure synthetics without noise. (b) Generated noise. (c) Final waveforms.

ADAM (Kingma & Ba [2014\)](#page-16-0). For the different tasks, the activations of the last layers are sigmoid,softmax, and ReLU (Glorot *et al.* [2011\)](#page-16-0) functions; the dropout rates were 0.2, 0.5, and 0.5, respectively. We designed the magnitude estimation and slip distribution tasks as regression problems, and the rupture range task a classification problem; therefore, different loss functions, namely, the mean square error (MSE) and the categorical cross-entropy (CCE), are chosen as defined below:

$$MSE = \frac{1}{N} \sum_{i=1}^{N} (y_i - p_i)^2,$$
 (4)

$$CCE = -\sum_{i=1}^{N} \sum_{j=1}^{C} y_{ij} \cdot \log p_{ij},$$
 (5)

where *N* is the number of samples, *C* is the number of classes, *y* is the true label and *p* is the predicted value. We trained our model on TensorFlow (Abadi *et al.* [2016\)](#page-15-0). To finalize the model, we retained the weights from the best-performing epoch based on the minimum validation loss during the combined training phase, where the total loss constituted the sum of three distinct losses. We froze the shared encoder from the preeminent pre-trained model and proceeded to fine-tune each of the three decoder branches individually, preserving the weights from their respective best epochs and considering their losses independently. By immobilizing the other two branches while optimizing each one, we ensured that upon completion of training, the model represented the optimal integration of all three branches.

<span id="page-5-0"></span>![](_page_5_Figure_3.jpeg)

**Figure 5.** CLEAR model architecture with its input and outputs. The convolutional layer is shown as number of filters × (kernel size).

## **3 RESULTS**

# **3.1 Performance on testing data set**

We assessed the performance of CLEAR on the testing data set for magnitude and slip distribution. The allowable error of magnitude is generally ± 0.3 (Nan *et al.* [2019\)](#page-17-0). Therefore, to better quantify the magnitude estimation result, we assumed the tolerance of magnitude error was within this range and calculated the accuracy. Under these conditions, the average accuracy over time exceeded 96 per cent. At 32 s, the accuracy already exceeded 92 per cent, reflecting acceptable model performance, and continued to increase to over 99 per cent by 128 s. Fig. [7](#page-6-0) illustrates the predictions at our three time steps of 32, 64 and 128 s. Aside from the 90 per cent + accuracies, the mean absolute errors of the predicted magnitude were 0.13, 0.09 and 0.06, and the standard deviations were 0.17, 0.11 and 0.08, respectively. This time-dependent result can be interpreted as large earthquakes with longer durations relative to the length of the input

<span id="page-6-0"></span>![](_page_6_Figure_3.jpeg)

**Figure 6.** Process of labelling a slip distribution. The residual between original and restored slips is shown, which can be classified as acceptable.

![](_page_6_Figure_5.jpeg)

**Figure 7.** Model performance for magnitude estimation on testing data set. (a) Three snapshots of CLEAR's performance at 32, 64 and 128 s. Dots coloured by their true magnitudes show the *M*<sup>w</sup> predictions compared to the ground truth. Black bold dashed line denotes the 1:1 line; shaded area with thin black dashed lines denotes the ±0.3 error range. (b) Distributions of magnitude errors at 32, 64 and 128 s. The MAE and Std are shown in the text. Note that we take a logarithmic scale on the frequency axis to better show the error values with small numbers.

<span id="page-7-0"></span>time-series, which cannot accurately predict the final magnitude with short-term information.

For the slip distribution, we integrated the outputs of the other two branches through the inverse transformation of the labelling method described in Section 2.2, and restored them to the same form as the ground truth. Considering the complexity of this task, to comprehensively evaluate the prediction results, we consider three metrics: the maximum slip, defined as the maximum value of the final rupture slip amplitudes; the Intersection over Union (IoU), defined as the ratio of the intersection area between the predicted and ground truth regions to their union area; and the structural similarity index measure (SSIM) is defined as in the original study by Wang *et al.* (2004) (Supporting Information Text S2). They can be used to evaluate the maximum slip estimation, rupture range segmentation, and slip pattern with the main asperities (Fig. 8).

At 32, 64 and 128 s, the mean absolute values of the max slip misfits were 1.90, 1.47 and 1.26 m, and the standard deviations were 2.80, 2.03 and 1.64, respectively, improving significantly over time, as do the other two metrics. The IoU, reflecting the classification ability of the model to identify the ruptured part, was over 0.6, which decreased slightly with an increase in earthquake magnitude and improved slightly with an increase in time length. We set the range of the pixel values to (0, 1) by dividing the slip distribution of each rupture by its maximum slip and calculating the SSIM to focus on the slip pattern. Consequently, it was less affected by the magnitude of the earthquake because this portion of the errors reflected in the maximum slip error. From 32, 64, to 128 s, the SSIM roughly averaged 0.5, 0.6 and 0.7, indicating a steady increase. Note that the performances for the smallest ( $M_{\rm w} < 6.6$ ) and largest  $(M_{\rm w} > 8.1)$  magnitude events seem a bit poor, which is probably caused by the limited training samples. Besides, the influence of observation noise is greater for smaller earthquakes, and larger events usually involve diverse slip patterns that more challenging to be modelled. Moreover, magnitude estimation is more robust to time length, because the information over short periods of time is not sufficient to describe the slip distribution, especially when the earthquake is quite large, often resulting in a longer duration.

#### 3.2 Performance on the 2021 $M_{\rm w}$ 7.4 Maduo earthquake

To further verify the practicality of CLEAR, we applied it to a real scenario of the 2021  $M_{\rm w}7.4$  Maduo earthquake to predict its magnitude and slip distribution. For this purpose, we utilized data from the 12 GNSS stations nearest to the earthquake (see orange triangles in Fig. 1), with a time-series length of 90 s, as provided by Chen *et al.* (2022). It took only 29 ms on average to obtain predictions on a single CPU (Central Processing Unit) with 20 cores. The magnitude estimation results were satisfactory (Fig. 9). At 32 s, the model predicted a magnitude of 7.52, which was overestimated by approximately 0.12, with a probability of approximately 0.6. As time progressed, the predicted magnitude was updated to 7.43 at 64 s with a significantly high probability of over 0.9. Both misfits are within the error tolerance of  $\pm 0.3$  and can be regarded as successful estimations, especially at 64 s with a difference between the pseudo ground truth of only 0.03.

Conventional geodetic EEW algorithms for determining magnitude are primarily derived from the PGD- $M_{\rm w}$  scaling law, which is a comprehensive summary of numerous actual events. PGD, namely peak ground displacement, is defined as follows:

PGD 
$$(t) = \max\left(\sqrt{E(t)^2 + N(t)^2 + Z(t)^2}\right),$$
 (6)

where E(t), N(t) and Z(t) are the three components of the GNSS displacement time-series. In this study, we compared our magnitude estimates with the three laws proposed by Melgar *et al.* (2015), Crowell *et al.* (2016) and Ruhl *et al.* (2019) (Fig. 10). These scaling laws are summarized based on extensive data of significant earth-quakes worldwide using

$$\log(PGD) = A + B \times M_{w} + C \times M_{w} \times \log(R), \tag{7}$$

where R is the hypocentral distance between the hypocentre and a station, and A, B and C are constants derived from the statistical analysis (Table 1). Ruhl *et al.* (2019) reported the PGD in metres, whereas the other two articles utilized centimetres as the unit of measurement.

Our model performs better at 32 s when the magnitude values of the PGD- $M_{\rm w}$  scaling methods continue to increase, with significant underestimations of approximately 0.36, 0.5 and 0.72. Such underestimation may lead to trivialization and shorten the time taken to take refuge. Although they are later revised accurately, with the first point falling within the error range at about 35 s, only after about 55 s can they all finally report the magnitude accurately within the error range and become stable. However, different laws yield varying results, leading to a dilemma in the selection of a law. Moreover, the PGD- $M_{\rm w}$  scaling laws require exact earthquake locations, which may lead to an estimation lag or introduce additional errors. In contrast, the CLEAR can estimate the magnitude more accurately without any external input or additional options.

For the rupture range (Fig. 11), our model predicts the approximate range of the real rupture to be approximately 170 km long and 20 km deep at 32 s. However, because the southeastern part of the real rupture is beyond the end of our selected fault, the model predicts that the rupture will be longer in the northwest, which is incorrect. At 64 s, the model corrects the prediction and still suffers from the lack of an eastern fault. Although this extension must be ignored and most rupture segments do not occur on the known fault, the predicted result closely matches part of the real rupture trace within the capacity range. Both slip distribution predictions indicated that the earthquake propagated bilaterally while rupturing asymmetrically, and the major asperity was southeast of the hypocentre, with a maximum slip of approximately 6 m, which was above the hypocentre at a depth interval of 4-8 km. The other asperity with smaller slips is inferred from both results in the northwest, whereas it spreads longer and has a relatively higher peak slip at 32 s. Moreover, both slip results are mainly concentrated on the eastern edge, which implies that there may be blind faults that rupture in this direction, which is consistent with the observed rupture trace

We compared our slip distribution results at 64 s to those of several published slip inversion models. The maximum slip inverted by Guo et al. (2022) reached 9.3 m, which was much larger than our result, and the slip distribution with approximately five asperities was deeper and larger in the northwest region. Chen et al. (2022) assumed that the depth of the rupture was 30 km and distinguished four asperities, two with peak slips over 3 m and 4 m located to the southeast of the epicentre, and the other two with over 2 m of peak slip located in the northwest. Lyu et al. (2022) obtained analogous results; however, their maximum slip was ~5 m and the slip depth for the southeastern segments was deeper than that for the northwestern segments. This is also the case in Yue et al. (2022), whose model showed three asperities with peak slips of approximately 3, 4 and 5 m, which is similar to our results, except for the lack of a southeastern segment and larger slip around the hypocentre. All the present studies suggest a main asperity on the southeast blind fault,

<span id="page-8-0"></span>![](_page_8_Figure_3.jpeg)

**Figure 8.** Model performance for slip distribution on testing data set. (a) Three snapshots of CLEAR's performance at 32, 64 and 128 s (from left to right). Dots coloured by their true magnitudes show the max slip predictions compared to the ground truth. Black bold dashed line denotes the 1:1 line. (b) Distributions of max slip errors at 32, 64 and 128 s, with a logarithmic scale on the frequency axis. The MAE and Std are shown in the text. (c) IoU and (d) SSIM between model output and ground truth, as a function of magnitude. Shades show the distribution of IoU and SSIM as a function of *M*w. The black solid and dashed lines show the 50th, 25th and 75th percentiles of the IoU and SSIM in *M*<sup>w</sup> bins.

<span id="page-9-0"></span>![](_page_9_Figure_3.jpeg)

Figure 9. Model performance of magnitude estimation on the real  $2021 M_w 7.4$  Maduo earthquake. (a) Probability distribution of predicted magnitude at 32 s. The dashed blue and black lines indicate the magnitudes corresponding to the peak probability and the pseudo ground truth. (b) Same as (a) but at 64 s.

![](_page_9_Figure_5.jpeg)

Figure 10. Model performance of magnitude estimation on the real 2021  $M_{\rm w}$  7.4 Maduo earthquake compared to three PGD- $M_{\rm w}$  scaling methods. Black dashed lines represent the  $\pm$  0.3 error range.

Table 1. Different parameters in three previous studies.

| A      | В     | С      | Origin                       |
|--------|-------|--------|------------------------------|
| -5.919 | 1.009 | -0.145 | Ruhl <i>et al.</i> (2019)    |
| -6.687 | 1.500 | -0.214 | Crowell <i>et al.</i> (2016) |
| -4 434 | 1.047 | -0.138 | Melgar <i>et al.</i> (2015)  |

which may also be the reason why our maximum slip is slightly larger than most of them because of the superposition of the lacking part. However, in general, our model accurately predicts the rupture range in a known part, determines the maximum slip with acceptable error, locates the two main asperities, and implies the rupture of the southeast blind faults.

# 3.3 Application to the 2023 Turkey doublet by transfer learning

To test the applicability of our method, we further applied the model to the recent 2023 *M* 7.8 and *M* 7.6 Turkey doublet (Dal Zilio & Ampuero 2023). Following the same approach as described in

<span id="page-10-0"></span>![](_page_10_Figure_3.jpeg)

**Figure 11.** Model performance of slip distribution prediction on the real 2021 *M*<sup>w</sup> 7.4 Maduo earthquake. (a) Slip distributions on the whole fault integrated by outputs of two slip distribution branches at 32 and 64 s. Blue stars denote the approximate position of the source corresponding to our selected fault. (b) Rupture range predictions in horizontal direction compared to the observed rupture trace at 32 and 64 s. Blue stars denote the epicentre from Lyu *et al.* [\(2022\)](#page-17-0).

Section [2.1,](#page-1-0) we first generated synthetic ruptures and corresponding GNSS displacement waveforms for each causative fault (see Fig. [12\)](#page-11-0), and then used transfer learning (Pan & Yang [2010;](#page-17-0) Tan *et al.* [2018;](#page-17-0) Zhuang *et al.* [2021;](#page-17-0) Yu *et al.* [2022\)](#page-17-0) to establish the CLEAR model for Turkey by fine-tuning the baseline model of Maduo on new data. We froze the shared encoder and optimized each of the three decoder branchesindividually, and this method has been applied in many fields of seismology, such as seismic phase selection (Chai *et al.* [2020\)](#page-16-0), earthquake ground shaking prediction (Jozinovic *et al.* [2022\)](#page-16-0), and magnitude estimation (Zhu *et al.* [2023\)](#page-17-0). Since transfer learning is relatively robust to data counts, to reduce the computation cost, only half of the scenarios are generated for each fault.

The updated model was applied to the 2023 Turkey doublet to predict their magnitude and slip distribution. Data from 13 and 16 GNSS stations are utilized for the *M*<sup>w</sup> 7.8 and *M*<sup>w</sup> 7.6 events (Fig. [12\)](#page-11-0), with the time-series lengths of both at 130 s (https://www. [tusaga-aktif.gov.tr/Web/DepremVerileri.aspx\).](https://www.tusaga-aktif.gov.tr/Web/DepremVerileri.aspx)

The magnitude estimation performance remained acceptable (Fig. [13\)](#page-11-0). For the *M*<sup>w</sup> 7.8 main shock, the model predicted magnitudes of 7.61, 7.70 and 7.77, with probabilities of about 0.6, 0.85 and 0.95 at 32, 64 and 128 s, respectively. For the *M*<sup>w</sup> 7.6 main shock, the predicted magnitudes were 7.67, 7.60 and 7.63, with probabilities of about 0.8, 0.85 and 0.9, at 32, 64 and 128 s, respectively. In addition to having errors within the tolerance range, all the estimations were sufficiently small to be successful.

Notably, the magnitudes of these two earthquakes varied across different institutions and studies (Jiang *et al.* [2023\)](#page-16-0), despite the use of *M*<sup>w</sup> 7.8 and 7.6 to quantify the discrepancy (Table [2\)](#page-12-0).

We also compared the magnitude estimations with three PGD-*M*<sup>w</sup> scaling laws' results (Fig. [14\)](#page-12-0). For the *M*<sup>w</sup> 7.8 main shock, although all methods performed well after 70 s, the scaling laws still suffered significant underestimation at 32 s, with errors of about 1.1, 1.6 and 1.8. For the *M*<sup>w</sup> 7.6 main shock, the results were similar. While only around 64 s can the scaling laws work, two of them overestimate even exceeding 0.3 after 80 s. By contrast, our method has acceptable estimation at each time step.

At 32 s, our model underestimated the maximum slip for the *M*<sup>w</sup> 7.8 earthquake (with ∼5 m which was too small) and overestimated the rupture range for the *M*<sup>w</sup> 7.6 earthquake (with the entire selected fault which was too large), indicating that such a short time does not contain enough information to accurately predict slips for the doublet. At 64 s, our model extracted a rupture range of approximately 230 km long and 20 km deep for the *M*<sup>w</sup> 7.8 main shock with a missing segment of approximately 80 km in the far southwest and of approximately 110 km long and 28 km deep for the *M*<sup>w</sup> 7.6 main shock with a missing segment of approximately 50 km in the far east (Fig. [15c](#page-13-0)). The model revealed two main asperities of *M*<sup>w</sup> 7.8 event with a peak slip of over 10 m located around the hypocentre and on the northeast segment, and three asperities of *M*<sup>w</sup> 7.6 event with a peak slip of over 11 m located around the hypocentre, on the west segment, and approximately 40 km east of the hypocentre. At 128 s, the *M*<sup>w</sup> 7.8 and 7.6 earthquakes were given rupture ranges of approximately 250 km long and 25 km deep and approximately 160 km long and 20 km deep, respectively (Fig. [15f](#page-13-0)). However, the situation beyond the end of the selected fault occurred again southwest of the *M*<sup>w</sup> 7.8 rupture at approximately 50 km. Except for the analogous parts that were not in our selected faults, the predictions generally matched quite well. The slip distributions at this time step are refinements and updates of the previous results. At least four asperities of the *M*<sup>w</sup> 7.8 event were distinguished by clear slip gaps, and the one around the hypocentre was longer and divided into two or three entities. The eastern asperity of the *M*<sup>w</sup> 7.6 event was identified more specifically, located completely east of the hypocentre, the slips of which on the new segment of approximately 50 km are relatively smaller. Note that all significant slips spread shallower than the hypocentre depths of approximately 15 and 12 km for the *M*<sup>w</sup> 7.8 and 7.6 events.

We also compared our slip-distribution results at 128 s with those of several published studies. Melgar *et al.* [\(2023\)](#page-17-0) applied a length of ∼350 km for *M*<sup>w</sup> 7.8 earthquake, which is larger than that used in most studies, and believed that the ruptures of the two faults intersect in the northeast. The maximum slips exceeded 8 m for both events, which were smaller than ours. In their results, there are three main asperities for *M*<sup>w</sup> 7.8 event with the peak slip of the southwest being larger than our result, and the *M*<sup>w</sup> 7.6 event ruptures are more uniform in the western half, suggesting larger slips than ours in the deep part. The slip model of Barbot *et al.* [\(2023\)](#page-15-0) reveals that the maximum slips are 8 and 12 m, and distinguishes about four and three asperities for the *M*<sup>w</sup> 7.8 and 7.6 events, respectively. Their slip patterns are similar to our results, while our model for the *M*<sup>w</sup> 7.8 event shows more slips in the southwesternmost due to

<span id="page-11-0"></span>![](_page_11_Figure_3.jpeg)

**Figure 12.** Map of the selected faults from fault database and GNSS stations. The black line represents our selected faults for two main shocks. The triangles indicate the 20 GNSS stations nearby, 4 of which are used for data coverage study in Section [4.2.](#page-12-0) The red circle and blue square symbols show the station records used for the *M*<sup>w</sup> 7.8 and *M*<sup>w</sup> 7.6, respectively. The inset map indicates the panorama of Turkey.

![](_page_11_Figure_5.jpeg)

**Figure 13.** Model performance of magnitude estimation on the 2023 Turkey doublet. (a) (from top to bottom) Probability distributions of predicted magnitudes for the *M*<sup>w</sup> 7.8 main shock at 32, 64 and 128 s. The dashed blue and black lines indicate the magnitude corresponding to the peak probability and the pseudo ground truth. (b) Same as (a) but for the *M*<sup>w</sup> 7.6 main shock.

<span id="page-12-0"></span>![](_page_12_Figure_3.jpeg)

Figure 14. Model performance of magnitude estimation on the 2023 Turkey doublet compared to three PGD- $M_{\rm w}$  scaling methods. (a) and (b) are for the  $M_{\rm w}$  7.8 and 7.6 earthquake. Black dashed lines represent the  $\pm 0.3$  error range.

Table 2. Magnitudes from different institutions

| Institution | Event 1        | Event 2             |
|-------------|----------------|---------------------|
| CENC        | $M_{ m w} 7.8$ | $M_{\mathrm{w}}7.8$ |
| GCMT        | $M_{ m w}$ 7.8 | $M_{ m w}7.7$       |
| USGS        | $M_{ m w}$ 7.8 | $M_{ m w}$ 7.5      |
| GFZ         | $M_{ m w}$ 7.7 | $M_{\rm w}7.6$      |
| AFAD        | $M_{ m w}$ 7.7 | $M_{\rm w}7.6$      |

the lack of segmentation there compared to the actual rupture trace, and there are also differences existing in shallow areas from the surface to about 4 km depth. The maximum slips of Jia  $et\ al.\ (2023)$  were over 8 m and 10 m for the  $M_{\rm w}$  7.8 and 7.6 events, respectively, which is almost consistent with our results. They distinguished three asperities northeast of the hypocentre, with two in the southwest for  $M_{\rm w}$  7.8 event, one more than our prediction, and two asperities for the  $M_{\rm w}$  7.6 event, one less than ours but with larger slips at depth. Note that all slip patterns of the  $M_{\rm w}$  7.8 earthquake suggest a maximum slip near the northeast of its hypocentre, whereas our results provide the most northeast asperity. This may have been caused by the failure to obtain usable data from the three GNSS stations near this segment. However, the predictions are relatively reasonable, even if the GNSS data are the only information; indeed, the results at 64 s also have a certain reference value.

Overall, we regard our model performance as acceptable, showing that our method is feasible and that it is possible to characterize new large continental earthquakes using transfer learning in different regions.

#### 4 DISCUSSIONS

#### 4.1 Reasonability of synthetic rupture scenario

We compared the records of the 2021  $M_{\rm w}$  7.4 Maduo earthquake with the synthetic events in the training data set. Using a grid search method, we identified the best-fitting event from the training data set by calculating the correlation coefficient between the synthetic and observed GNSS displacement time-series (Fig. 16). We found that the slip distribution was intuitively similar to the slip models described in Section 3.2. Specifically, the simulated event had a magnitude of 7.37, rupture length of  $\sim$ 120 km, rupture width of  $\sim$ 20 km, and hypocentre of (98.2491°E, 34.6059°N, 8.86 km), which are also similar to those of the model proposed by Lyu *et al.* (2022) with a magnitude of 7.4, rupture length of

 $\sim\!160$  km, rupture width of  $\sim\!18$  km, and hypocentre of (98.3541°E, 34.6242°N, 8.0 km). Note that the selected fault lacked a southeastern segment of approximately 40 km. This suggests that large earthquake kinematics can be modelled, thereby addressing the problem of rarity in large earthquake analyses.

In addition, the importance of various fault geometries is worth highlighting, as merely setting faults to be the same as the known ones would yield poor-fitting simulations, which could negatively impact the performance of our model. Fault geometry is a crucial determinant in all aspects of an earthquake. However, Fig. 11(b) clearly illustrates the disparity between the surface rupture of the actual 2021  $M_{\rm w}$  7.4 Maduo earthquake and a known fault from the fault database. The actual rupture deviated significantly from the fault we set and involved the activation of multiple faults, which undoubtedly exerted a critical influence on the seismic characterization. Moreover, the 2023 Turkey doublet ruptured more consistently with known faults than the 2021  $M_{\rm w}$  7.4 Maduo earthquake, and its characterization results were relatively better, which further demonstrates this point. Regrettably, it is almost impossible for a real rupture to exactly match a known fault or even a selected fault with an artificial adjustment; therefore, such errors are inevitable.

#### 4.2 Influence of data coverage

The distribution of the stations is important when characterizing earthquakes. To evaluate the performance of CLEAR on sparse or non-uniform data, we tested the best-performing  $M_{\rm w}$  7.6 Turkey earthquake with a 128 s time-series using three different station distributions (Fig. 17). The first distribution aimed to understand the influence of the number of stations (Case 1). It consists of the four orange stations shown in Fig. 11 that are still located with acceptable azimuthal coverage. The other two distributions were designed to explore uneven data with seven stations located west of the fault (Case 2) and nine stations located east of the fault (Case 3). Notably, CLEAR is relatively robust to station distributions in the magnitude estimation task. Across all the scenarios, the model yielded good results, with the predicted magnitudes falling within the allowable error range. Regarding the slip distribution, Cases 1 and 2 can still obtain rough slip patterns with reasonable peak slips. However, our model failed in Case 3 when the rupture range was too short, the maximum slip was too small, the slip pattern was apparently wrong and even the magnitude error was relatively large. Note that the slips are mainly concentrated in the west, suggesting

<span id="page-13-0"></span>![](_page_13_Figure_3.jpeg)

**Figure 15.** Model performance of slip distribution prediction on the 2023 Turkey doublet. (a, b) Slip distributions on the whole fault at 64 and 128 s for the *M*<sup>w</sup> 7.8 main shock. Blue stars indicate the approximate positions of the sources corresponding to our selected faults. (c) Rupture range predictions in horizontal direction compared to the observed rupture traces at 64 s for the *M*<sup>w</sup> 7.8 and 7.6 main shocks. Blue stars denote the epicentres from AFDF. (d, e) Same as (a, b) but for the *M*<sup>w</sup> 7.6 main shock. (f) Same as (c) but at 128 s.

that data sparsity in the near field of the main slips may lack the necessary information for accurate characterization.

#### **4.3 Limitations and potential improvements**

Evidently, CLEAR can extract intricate rupture featuresfrom GNSS time-series data. It surpasses other HR-GNSS methods for accurately estimating earthquake magnitudes and shows promising potential for slip distribution prediction. Despite these impressive results, there are notable limitations that must be addressed to further enhance its performance in the future.

The system was tailored for a specific study area. The simulated data and the designed network geometry are both limitations when CLEAR is trained. Consequently, for other faults, we must use different stations, generate new data and perform transfer training on the models for different scenarios. Although this has proven feasible, it is cumbersome to train each time on different station distributions, fault geometries and simulated data sets. Improving the generalizability of a model is a challenging issue for the academic community. As far as our problem is concerned, graph neural network (Bilal *et al.* [2022\)](#page-16-0) and Bayesian DL (Mousavi & Beroza [2020a\)](#page-17-0) could be helpful. In addition, we addressed different input lengths by changing the number of layers in the encoder. Further research and improvements are required from adaptive processing to real-time processing.

Besides, earthquakes may occur on unmapped faults, making prior constraints inappropriate. For example, for the 2023 Turkey doublet, if we wrongly assume that the *M*<sup>w</sup> 7.6 earthquake ruptured the nearby *M*<sup>w</sup> 7.8 fault, while our model can still provide a rough estimation for the position of the asperities, the rupture range, slip and magnitude will be overestimated (see Supporting Information Fig. [S3\)](https://academic.oup.com/gji/article-lookup/doi/10.1093/gji/ggae140#supplementary-data). The pick probability is also as low as 0.6, indicating a high uncertainty. From other perspective, this may imply that our model can implicitly determine which fault ruptures and the prediction with low probability should be considered with caution.

The GNSS-based approach is primarily suitable for analysing large seismic events with magnitudes of *M*<sup>w</sup> 7+ (Crowell *et al.* [2013;](#page-16-0) Melgar *et al.* [2015\)](#page-17-0). For smaller events, they are often obscured by relatively high levels of noise in GNSS data, making it challenging to analyse them reliably (Chen *et al.* [2018\)](#page-16-0). Therefore, GNSS-based methods are typically used in conjunction with traditional waveform-based techniquesto obtain complementary information. The proposed noise model is based on stations mostly along the North American coast, which may not be appropriate for our study area. Modelling specific HR-GNSS noise characteristics or even developing new algorithms for real-time data denoising may improve the model performance to a maximum extent in the future.

DL techniques usually operate in a 'black-box' operation mode, which leads to poor interpretability of the results (Castelvecchi [2016\)](#page-16-0). This means that it is difficult for humans to understand the process meaningfully. There remains a challenge because the extracted features are too abstract, and there is no reasonable or interpretable mapping relationship from the GNSS time-series to the three different outputs. In addition, the selection of the model architecture and hyperparameters is often performed through trials without a clear rationale, making it challenging to find a universal model for all scenarios. The magnitude and slip distributions are

<span id="page-14-0"></span>![](_page_14_Figure_3.jpeg)

**Figure 16.** Example of grid-searching from the training data set and its slip pattern. (a) Three components of GNSS time-series from the real observation and the best-fitting simulation, respectively. (b) Slip distribution of the best-fitting simulation. Blue star indicates the hypocentre.

closely correlated. Certain transformations and integrations applied to the slip distribution of the subfaults can yield the corresponding magnitudes. However, this theoretical constraint is not reflected in model learning. Designing a new system with physical constraints can alleviate this problem.

Finally, there are other earthquake parameters worth noting. When predicting the slip distribution on the 2023 Turkey doublet, we obtained the epicentre to determine the fault on which the rupture occurred, indicating the importance of earthquake location. Furthermore, it is feasible to estimate direct losses associated with an event (Kim *et al.* [2020\)](#page-16-0). Our system can be considered successful in terms of its magnitude and slip distribution. We expect to expand its capabilities to include further estimations and transform our response into a forecast.

<span id="page-15-0"></span>![](_page_15_Figure_3.jpeg)

**Figure 17.** Magnitude estimation and slip distribution prediction performance on different data coveragesfor the Turkey *M*<sup>w</sup> 7.6 earthquake. (a, b) Performances of magnitude and slip distribution on four near-field stations. [(c, d) and (e, f)] Same as (a, b), but on 7 western stations and 9 eastern stations, respectively.

## **5 CONCLUSION**

The timely characterization of large earthquakes is of vital importance for early prevention and disaster mitigation. In this study, we propose a DL system called CLEAR to obtain earthquake source parameters of magnitude and slip distribution shortly after the origin. Our system can directly extract magnitude and slip information from the HR-GNSS time-series and evolutionarily update the estimations over time. It can report a reliable magnitude in approximately half a minute after an event occurs and acceptably predict the rupture range and slip pattern at a certain time step with sufficient information, without knowing the real rupture trace or hypocentre. We successfully applied the system to the 2021 Maduo earthquake and the 2023 Turkey doublet, revealing the feasibility of using DL techniques with HR-GNSS data as a supplementary method for earthquake early warning.

# **ACKNOWLEDGMENTS**

This study is funded by the National Natural Science Foundation of China (Grant 42074024) and the Guangdong Provincial Key Laboratory of Geophysical High-resolution Imaging Technology (2022B1212010002). GWissupported by the InternationalTraining Program for Outstanding Early Career Scientists in Universities, funded by the Guangdong Provincial Department of Education. Invaluable comments and suggestions from editor Bertrand Rouet-Leduc and two anonymousreviewers have improved our manuscript greatly.

#### **AUTHOR CONTRIBUTIONS**

WC: Methodology, writing. KC: Supervision, conception, project administration, funding acquisition, writing & editing. GW: Review & editing. ML: Review & editing. FZ: Algorithm guidance.

## **SUPPORTING INFORMATION**

Supplementary data are available at [GJI](https://academic.oup.com/gji/article-lookup/doi/10.1093/gji/ggae140#supplementary-data) online.

#### **Supplementary mateial.pdf**

Please note: Oxford University Press are not responsible for the content or functionality of any supporting materials supplied by the authors. Any queries (other than missing material) should be directed to the corresponding author for the paper.

# **DATA AVA I L A B I L I T Y**

The 1-Hz GNSS displacement waveforms were obtained from Chen *et al.* [\(2022\)](#page-16-0) for the 2021 Maduo event and from TUSAGA-Aktif (ht [tps://www.tusaga-aktif.gov.tr/\)](https://www.tusaga-aktif.gov.tr/) for the 2023 Turkey doublet. GMT (Generic Mapping Tool; Wessel *et al.* [2013\)](#page-17-0) and Python (https://ww [w.python.org\)](https://www.python.org) were used to plot the figures. Mudpy is available at github [\(https://github.com/dmelgarm/Mudpy\)](https://github.com/dmelgarm/Mudpy) and the TensorFlow can be found at [https://www.tensorflow.org/.](https://www.tensorflow.org/)

#### **REFERENCES**

[Abadi,](#page-4-0) [M.](#page-4-0) *et al.* 2016. TensorFlow: a system for large-scale machine learning, in *Proceedings of Osdi'16: 12th Usenix Symposium on Operating Systems Design and Implementation,* pp. 265–283. <Go to ISI>://WOS:000569062400017. USENIX Association, Savannah, GA. [Allen,](#page-0-0) [R.M.](#page-0-0) & Melgar, D. 2019. Earthquake early warning: advances, scientific challenges, and societal needs, *Annu. Rev. Earth [Planet.](http://dx.doi.org/https://doi.org/10.1146/annurev-earth-053018-060457) Sci.,* **47,** 361–388.

[Barbot,](#page-10-0) [S.,](#page-10-0) Luo, H., Wang, T., Hamiel, Y., Piatibratova, O., Muhammad, T., Braitenberg, C. & Gurbuz, G. 2023. Slip distribution of the February 6, 2023 *M*<sup>w</sup> 7.8 and *M*<sup>w</sup> 7.6, Kahramanmaras¸, Turkey earthquake sequence in the East Anatolian Fault Zone, *[Seismica,](http://dx.doi.org/10.26443/seismica.v2i3.502)* **3**(2), doi: 10.26443/seismica.v2i3.502.

- <span id="page-16-0"></span>[Bilal,](#page-13-0) [M.A.,](#page-13-0) Ji, Y.J., Wang, Y.Z., Akhter, M.P. & Yaqub, M. 2022. An early warning system for earthquake prediction from seismic data using batch normalized graph convolutional neural network with attention mechanism (BNGCNNATT), *[Sensors,](http://dx.doi.org/https://doi.org/ARTN 6482)* **22**(17), 6482.
- [Blaser,](#page-1-0) [L.,](#page-1-0) Kruger, ¨ F., Ohrnberger, M. & Scherbaum, F. 2010. Scaling relations of earthquake source parameter estimates with special focus on subduction environment, *Bull. [seism.](http://dx.doi.org/https://doi.org/10.1785/0120100111) Soc. Am.,* **100**(6), 2914–2926.
- [Boore,](#page-0-0) [D.M.](#page-0-0) & Bommer, J.J. 2005. Processing of strong-motion accelerograms: needs, options and consequences, *Soil Dyn. [Earthq.](http://dx.doi.org/https://doi.org/10.1016/j.soildyn.2004.10.007) Eng.,* **25**(2), 93–115.
- [Castelvecchi,](#page-13-0) [D.](#page-13-0) 2016. Can we open the black box of AI?, *Nat. [News,](http://dx.doi.org/10.1038/538020a)* **538**(7623), 20–23.
- [Chaid,](#page-10-0) [C.P.](#page-10-0) *et al.* 2020. Using a deep neural network and transfer learning to bridge scales for seismic phase picking, *[Geophys.](http://dx.doi.org/https://doi.org/ARTN e2020GL088651) Res. Lett.,* **47**(16), e2020GL088651.
- [Chen,](#page-13-0) [K.,](#page-13-0) Liu, Z., Liang, C. & Song, Y.T. 2018. Towards the application of seismogeodesy in central Italy: a case study for the 2016 August 24 Mw 6.1 Italy earthquake modelling, *[Geophys.](http://dx.doi.org/10.1093/gji/ggy089) J. Int.,* **213**(3), 1647–1658.
- [Chen,](#page-1-0) [K.,](#page-1-0) Feng, W., Liu, Z. & Song, Y.T. 2018. 2017 Mw 8.1 Tehuantepec earthquake: deep slip and rupture directivity enhance ground shaking but weaken the tsunami, *[Seismol.](http://dx.doi.org/10.1785/0220170277) Res. Lett.,* **89**(4), 1314–1322.
- [Chen,](#page-1-0) [K.J.,](#page-1-0) Avouac, J.P., Geng, J.H., Liang, C.R., Zhang, Z.G., Li, Z.C. & Zhang, S.P. 2022. The 2021 *M*<sup>w</sup> 7.4 Madoi earthquake: an archetype bilateral slip-pulse rupture arrested at a splay fault, *[Geophys.](http://dx.doi.org/https://doi.org/ARTN e2021GL095243) Res. Lett.,* **49**(2), e2021GL095243.
- [Chen,](#page-1-0) [L.C.,](#page-1-0) Papandreou, G., Kokkinos, I., Murphy, K. & Yuille, A.L. 2018. DeepLab: semantic image segmentation with deep convolutional nets, atrous [convolution,](http://dx.doi.org/https://doi.org/10.1109/Tpami.2017.2699184) and fully connected CRFs, *IEEE Trans. Pattern Anal. Mach. Intell.,* **40**(4), 834–848.
- [Cheng,](#page-1-0) [J.,](#page-1-0) Rong, Y.F., Magistrale, H., Chen, G.H. & Xu, X.W. 2020. Earthquake rupture scaling relations for mainland China, *[Seismol.](http://dx.doi.org/https://doi.org/10.1785/0220190129) Res. Lett.,* **91**(1), 248–261.
- [Cheng,](#page-0-0) [Y.F.,](#page-0-0) Hauksson, E. & Ben-Zion, Y. 2023. Refined earthquake focal mechanism catalog for Southern California derived with deep learning algorithms, *J. [geophys.](http://dx.doi.org/https://doi.org/ARTN e2022JB025975) Res.,* **128**(2), e2022JB025975.
- [Chung,](#page-0-0) [A.I.,](#page-0-0) Meier, M.A., Andrews, J., Bose, ¨ M., Crowell, B.W., McGuire, J.J. & Smith, D.E. 2020. ShakeAlert earthquake early warning system performance during the 2019 Ridgecrest earthquake sequence, *Bull. seism. Soc. Am.,* **110**(4), [1904–1923.](http://dx.doi.org/https://doi.org/10.1785/0120200032)
- [Crowell,](#page-7-0) [B.W.](#page-7-0) *et al.* 2016. Demonstration of the Cascadia G-FAST geodetic earthquake early warning system for the Nisqually, Washington, earthquake, *[Seismol.](http://dx.doi.org/) Res. Lett.,* **87**(4), 930–943.
- [Crowell,](#page-13-0) [B.W.,](#page-13-0) Melgar, D., Bock, Y., Haase, J.S. & Geng, J.H. 2013. Earthquake magnitude scaling using seismogeodetic data, *[Geophys.](http://dx.doi.org/https://doi.org/10.1002/2013gl058391) Res. Lett.,* **40**(23), 6089–6094.
- Dal [Zilio,](#page-9-0) [L.](#page-9-0) & Ampuero, J.P. 2023. Earthquake doublet in Turkey and Syria, *[Commun.](http://dx.doi.org/https://doi.org/ARTN 71) Earth Environ.,* **4**(1), 71.
- [Deng,](#page-1-0) [Q.-d.](#page-1-0) 2003. Active tectonics and earthquake activities in China (in Chinese), *Earth Sci. Front.,* **10**(1), 66.
- [Frankel,](#page-0-0) [A.,](#page-0-0) Wirth, E., Marafi, N., Vidale, J. & Stephenson, W. 2018. Broadband synthetic seismograms for magnitude 9 earthquakes on the Cascadia Megathrust based on 3D simulations and stochastic synthetics, part 1: methodology and overall results, *Bull. [seism.](http://dx.doi.org/https://doi.org/10.1785/0120180034) Soc. Am.,* **108**(5a), 2347– 2369.
- [Geng,](#page-1-0) [J.H.,](#page-1-0) Pan, Y.X., Li, X.T., Guo, J., Liu, J.A., Chen, X.C. & Zhang, Y. 2018. Noise characteristics of high-rate multi-GNSS for subdaily crustal deformation monitoring, *J. [geophys.](http://dx.doi.org/https://doi.org/10.1002/2018jb015527) Res.,* **123**(2), 1987–2002.
- [Girshick,](#page-3-0) [R.](#page-3-0) 2015. Fast R-CNN, in *2015 IEEE [International](http://dx.doi.org/https://doi.org/10.1109/Iccv.2015.169) Conference on Computer Vision (ICCV),* Santiago, Chile, pp. 1440–1448.
- [Girshick,](#page-3-0) [R.,](#page-3-0) Donahue, J., Darrell, T. & Malik, J. 2014. Rich feature hierarchies for accurate object detection and semantic [segmentation,](http://dx.doi.org/https://doi.org/10.1109/Cvpr.2014.81) in *2014 IEEE Conference on Computer Vision and Pattern Recognition (CVPR),* Columbus, Ohio, USA, pp. 580–587.
- [Given,](#page-0-0) [D.D.,](#page-0-0) Cochran, E.S., Heaton, T., Hauksson, E., Allen, R., Hellweg, P., Vidale, J. & Bodin, P. 2014. Technical implementation plan for the ShakeAlert production system: An earthquake early warning system for

- the west coast of the United States, *Open-File Report 2014-1097*. U.S. Geological Survey, Reston, VA. pp. 2331–1258.
- [Glorot,](#page-4-0) [X.,](#page-4-0) Bordes, A. & Bengio, Y. 2011. Deep sparse rectifier neural networks, *J. Mach. Learn. Res.,* **15,** 315–323.
- [Grapenthin,](#page-1-0) [R.,](#page-1-0) Johanson, I.A. & Allen, R.M. 2014. Operational realtime GPS-enhanced earthquake early warning, *J. [geophys.](http://dx.doi.org/https://doi.org/10.1002/2014jb011400) Res.,* **119**(10), 7944–7965.
- [Guo,](#page-7-0) [R.M.,](#page-7-0) Yang, H.F., Li, Y., Zheng, Y. & Zhang, L.P. 2022. Complex slip distribution of the 2021 Mw 7.4 Maduo, China, earthquake: an event occurring on the slowly slipping fault, *[Seismol.](http://dx.doi.org/https://doi.org/10.1785/0220210226) Res. Lett.,* **93**(2a), 653– 665.
- [Hanks,](#page-1-0) [T.C.](#page-1-0) & Kanamori, H. 1979. A moment magnitude scale, *J. geophys. Res.,* **84**(B5), 2348–2350.
- [Hayes,](#page-1-0) [G.P.,](#page-1-0) Moore, G.L., Portner, D.E., Hearne, M., Flamme, H., Furtney, M. & Smoczyk, G.M. 2018. Slab2, a comprehensive subduction zone geometry model, *[Science,](http://dx.doi.org/https://doi.org/10.1126/science.aat4723)* **362**(6410), 58–61.
- [He,](#page-3-0) [K.M.,](#page-3-0) Zhang, X.Y., Ren, S.Q. & Sun, J. 2015. Delving deep into rectifiers: surpassing Human-level performance on ImageNet classification, *2015 IEEE International Conference on Computer Vision (ICCV),* Santiago, Chile, pp. 1026–1034.
- [Ioffe,](#page-1-0) [S.](#page-1-0) & Szegedy, C. 2015. Batch normalization: accelerating deep network training by reducing internal covariate shift, in *Proceedings of the 32nd International Conference on Machine Learning,* **37,** Lille, France, pp. 448–456. <Go to ISI>://WOS:000684115800048.
- [Jia,](#page-12-0) [Z.](#page-12-0) *et al.* 2023. The complex dynamics of the 2023 Kahramanmaras¸, Turkey, *M*<sup>w</sup> 7.8–7.7 earthquake doublet, *[Science,](http://dx.doi.org/https://doi.org/10.1126/science.adi0685)* eadi0685.
- [Jiang,](#page-10-0) [X.Y.,](#page-10-0) Song, X.D., Li, T. & Wu, K.X. 2023. Moment magnitudes of two large Turkish earthquakes on February 6, 2023 from long-period coda, *[Earthq.](http://dx.doi.org/https://doi.org/10.1016/j.eqs.2023.02.008) Sci.,* **36**(2), 169–174.
- [Jozinovic,](#page-10-0) [D.,](#page-10-0) Lomax, A., Stajduhar, I. & Michelini, A. 2022. Transfer learning: improving neural network based prediction of earthquake ground shaking for an area with insufficient training data, *[Geophys.](http://dx.doi.org/https://doi.org/10.1093/gji/ggab488) J. Int.,* **229**(1), 704–718.
- [Kanamori,](#page-0-0) [H.](#page-0-0) 2005. Real-time seismology and earthquake damage mitigation, *Annu. Rev. Earth [Planet.](http://dx.doi.org/https://doi.org/10.1146/annurev.earth.33.092203.122626) Sci.,* **33,** 195–214.
- [Kanamori,](#page-0-0) [H.,](#page-0-0) Hauksson, E. & Heaton, T. 1997. Real-time seismology and earthquake hazard mitigation, *[Nature,](http://dx.doi.org/https://doi.org/Doi 10.1038/37280)* **390**(6659), 461–464.
- [Kendall,](#page-3-0) [A.,](#page-3-0) Gal, Y. & Cipolla, R. 2018. Multi-task learning using uncertainty to weigh losses for scene geometry and semantics, *2018 IEEE/CVF Conference on Computer Vision and Pattern [Recognition](http://dx.doi.org/https://doi.org/10.1109/Cvpr.2018.00781) (CVPR),* Salt Lake City, Utah, USA, pp. 7482–7491.
- [Kim,](#page-14-0) [T.,](#page-14-0) Song, J. & Kwon, O.S. 2020. Pre- and post-earthquake regional loss assessment using deep learning, *[Earthq.](http://dx.doi.org/https://doi.org/10.1002/eqe.3258) Eng. Struct. Dyn.,* **49**(7), 657–678.
- [Kingma,](#page-4-0) [D.](#page-4-0) & Ba, J. 2014. Adam: a method for stochastic optimization, *arXiv*. preprint arXiv:1412.6980.
- [Kong,](#page-0-0) [Q.K.,](#page-0-0) Trugman, D.T., Ross, Z.E., Bianco, M.J., Meade, B.J. & Gerstoft, P. 2019. Machine learning in seismology: turning data into insights, *[Seismol.](http://dx.doi.org/https://doi.org/10.1785/0220180259) Res. Lett.,* **90**(1), 3–14.
- [Kuang,](#page-0-0) [W.H.,](#page-0-0) Yuan, C.C. & Zhang, J. 2021. Real-time determination of earthquake focal mechanism via deep learning, *Nat. [Commun.,](http://dx.doi.org/https://doi.org/ARTN 1432)* **12**(1), 1432.
- [LeCun,](#page-0-0) [Y.,](#page-0-0) Bengio, Y. & Hinton, G. 2015. Deep learning, *[Nature,](http://dx.doi.org/https://doi.org/10.1038/nature14539)* **521**(7553), 436–444.
- [LeCun,](#page-1-0) [Y.,](#page-1-0) Boser, B., Denker, J.S., Henderson, D., Howard, R.E., Hubbard, W. & Jackel, L.D. 1989. Backpropagation applied to handwritten zip code recognition, *Neural [Comput.,](http://dx.doi.org/https://doi.org/10.1162/neco.1989.1.4.541)* **1**(4), 541–551.
- [LeVeque,](#page-1-0) [R.J.,](#page-1-0) Waagan, K., Gonzalez, F.I., Rim, D. & Lin, G. 2016. Generating random earthquake events for probabilistic tsunami hazard assessment, *Pure appl. [Geophys.,](http://dx.doi.org/https://doi.org/10.1007/s00024-016-1357-1)* **173**(12), 3671–3692.
- [Lin,](#page-0-0) [B.H.,](#page-0-0) Jin, X., Kang, L.C., Wei, Y.X., Li, J., Zhang, Y.M., Chen, H.F. & Zhou, S.W. 2021. The research of earthquake magnitude determination based on Convolutional Neural Networks, *Chin. J. [Geophys.-Chinese](http://dx.doi.org/://doi.org/10.6038/cjg2021O0370) Edition,* **64**(10), 3600–3611.
- [Lin,](#page-1-0) [J.T.,](#page-1-0) Melgar, D., Thomas, A.M. & Searcy, J. 2021. Early warning for great earthquakes from characterization of crustal deformation patterns with deep learning, *J. Geophys. [Res.-Solid](http://dx.doi.org/https://doi.org/ARTN e2021JB022703) Earth,* **126**(10), e2021JB022703.

- <span id="page-17-0"></span>[Long,](#page-1-0) [J.,](#page-1-0) Shelhamer, E. & Darrell, T. 2015. Fully convolutional networks for semantic segmentation, *IEEE Trans. Pattern Anal. Mach. Intell.,* **39**(4), 640–651.
- [Lyu,](#page-10-0) [M.,](#page-10-0) Chen, K.J., Xue, C.H., Zang, N., Zhang, W. & Wei, G.G. 2022. Overallsubshear but locally supershearrupture ofthe 2021 *M*<sup>w</sup> 7.4 Maduo earthquake from high-rate GNSS waveforms and three-dimensional In-SAR deformation, *[Tectonophysics,](http://dx.doi.org/https://doi.org/ARTN 229542)* **839,** 229542.
- [Maas,](#page-3-0) [A.L.,](#page-3-0) Hannun, A.Y. & Ng, A.Y. 2013. Rectifier nonlinearitiesimprove neural network acoustic models, *Proc. ICML,* **30**(1), 3
- [Meier,](#page-0-0) [M.A.](#page-0-0) *et al.* 2019. Reliable real-time seismic signal/noise discrimination with machine learning, *J. [geophys.](http://dx.doi.org/https://doi.org/10.1029/2018jb016661) Res.,* **124**(1), 788–800.
- [Melgar,](#page-7-0) [D.](#page-7-0) *et al.* 2015. Earthquake magnitude calculation without saturation fromthe scaling of peak ground displacement, *[Geophys.](http://dx.doi.org/https://doi.org/10.1002/2015gl064278) Res. Lett.,* **42**(13), 5197–5205.
- [Melgar,](#page-10-0) [D.](#page-10-0) *et al.* 2023. Sub- and super-shear ruptures during the 2023 Mw 7.8 and Mw 7.6 earthquake doublet in SE Turkiye. ¨ *[Seismica](http://dx.doi.org/10.26443/seismica.v2i3.387)*. **2**(3), doi: 10.26443/seismica.v2i3.387.
- [Melgar,](#page-1-0) [D.,](#page-1-0) Crowell, B.W., Melbourne, T.I., Szeliga, W., Santillan, M. & Scrivner, C. 2020. Noise characteristics of operational real-time high-rate GNSS positions in a large aperture network, *J. [geophys.](http://dx.doi.org/https://doi.org/ARTN e2019JB019197) Res.,* **125**(7), e2019JB019197.
- [Melgar,](#page-1-0) [D.,](#page-1-0) LeVeque, R.J., Dreger, D.S. & Allen, R.M. 2016. Kinematic rupture scenarios and synthetic displacement data: an example application to the Cascadia subduction zone, *J. [geophys.](http://dx.doi.org/https://doi.org/10.1002/2016jb013314) Res.,* **121**(9), 6658–6674.
- [Mousavi,](#page-13-0) [S.M.](#page-13-0) & Beroza, G.C. 2020a. Bayesian-deep-learning estimation of earthquake location from [single-station](http://dx.doi.org/https://doi.org/10.1109/Tgrs.2020.2988770) observations,*IEEE Trans. Geosci. Remote Sens.,* **58**(11), 8211–8224.
- [Mousavi,](#page-0-0) [S.M.](#page-0-0) & Beroza, G.C. 2020b. A machine-learning approach for earthquake magnitude estimation, *[Geophys.](http://dx.doi.org/https://doi.org/ARTN e2019GL085976) Res. Lett.,* **47**(1), e2019GL085976.
- [Mousavi,](#page-0-0) [S.M.](#page-0-0) & Beroza, G.C. 2022. Deep-learning seismology, *[Science,](http://dx.doi.org/https://doi.org/ARTN eabm4470)* **377**(6607), eabm4470.
- [Mousavi,](#page-0-0) [S.M.,](#page-0-0) Ellsworth, W.L., Zhu, W.Q., Chuang, L.Y. & Beroza, G.C. 2020. Earthquake transformer—an attentive deep-learning model for simultaneous earthquake detection and phase picking, *Nat. [Commun.,](http://dx.doi.org/https://doi.org/ARTN)* **11**(1), 3952.
- [Murray,](#page-0-0) [J.R.](#page-0-0) *et al.* 2018. Development of a geodetic component for the US West Coast Earthquake Early Warning System, *[Seismol.](http://dx.doi.org/https://doi.org/10.1785/0220180162) Res. Lett.,* **89**(6), 2322–2336.
- [Nan,](#page-5-0) [F.F.,](#page-5-0) Zhang, F., Gong, G.B., Lai, A.J., Huang, S.T. & Fen, Y. 2019. Preliminary analysis of magnitude degree in automatic rapid report of earthquakes in Xinjiang region, *Seismol. Geomagn. Obs. Res.,* **40**(4), 45–52. ( in Chinese)
- [Pan,](#page-10-0) [S.J.](#page-10-0) & Yang, Q.A. 2010. A survey on transfer learning, *IEEE Trans. Knowl. Data Eng.,* **22**(10), [1345–1359.](http://dx.doi.org/https://doi.org/10.1109/Tkde.2009.191)
- [Perol,](#page-0-0) [T.,](#page-0-0) Gharbi, M. & Denolle, M. 2018. Convolutional neural network for earthquake detection and location, *Sci. [Adv.,](http://dx.doi.org/https://doi.org/ARTN e1700578)* **4**(2), e1700578.
- [Pitarka,](#page-0-0) [A.,](#page-0-0) Graves, R., Irikura, K., Miyakoshi, K. & Rodgers, A. 2020. Kinematic rupture modeling of ground motion from the M7 Kumamoto, Japan Earthquake, *Pure appl. [Geophys.,](http://dx.doi.org/https://doi.org/10.1007/s00024-019-02220-5)* **177**(5), 2199–2221.
- [Ren,](#page-3-0) [S.Q.,](#page-3-0) He, K.M., Girshick, R. & Sun, J. 2016. Faster R-CNN: towards real-time object detection with region proposal networks, *IEEE transactions on pattern analysis and machine intelligence,* **39**(6), 1137–1149.
- [Ronneberger,](#page-1-0) [O.,](#page-1-0) Fischer, P. & Brox, T. 2015. U-Net: convolutional networks for biomedical image segmentation, in Navab, N., Hornegger, J., Wells, W. & Frangi, A.(eds) *Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015,* **9351,** Springer International Publishing, Cham, pp. 234–241.
- [Ross,](#page-0-0) [Z.E.,](#page-0-0) Meier, M.A. & Hauksson, E. 2018. P wave arrival picking and first-motion polarity determination with deep learning, *J. [geophys.](http://dx.doi.org/https://doi.org/10.1029/2017jb015251) Res.,* **123**(6), 5120–5129.

- [Ruhl,](#page-7-0) [C.J.](#page-7-0) *et al.* 2019. A global database of strong-motion displacement GNSS recordings and an example [application](http://dx.doi.org/https://doi.org/10.1785/0220180177) to PGD scaling, *Seismol. Res. Lett.,* **90**(1), 271–279.
- [Selvadurai,](#page-1-0) [P.A.](#page-1-0) & Glaser, S.D. 2017. Asperity generation and itsrelationship to seismicity on a planar fault: a laboratory simulation, *[Geophys.](http://dx.doi.org/https://doi.org/10.1093/gji/ggw439) J. Int.,* **208**(2), 1009–1025.
- [Srivastava,](#page-3-0) [N.,](#page-3-0) Hinton, G., Krizhevsky, A., Sutskever, I. & Salakhutdinov, R. 2014. Dropout: a simple way to prevent neural networks from overfitting, *J. Mach. Learn. Res.,* **15,** 1929–1958.
- [Tan,](#page-10-0) [C.Q.,](#page-10-0) Sun, F.C., Kong, T., Zhang, W.C., Yang, C. & Liu, C.F. 2018. A survey on deep transfer learning, in Kurkov ˚ a,´ V., Manolopoulos, Y., Hammer, B., Iliadis, L. & Maglogiannis, I.(eds) *Artificial Neural Networks and Machine Learning—ICANN 2018,* **11141,** Springer International Publishing, Cham, pp. 270–279.
- [Taroni,](#page-0-0) [M.,](#page-0-0) Spassiani, I., Laskin, N. & Barani, S. 2023. How many strong earthquakes will there be tomorrow? *[Front.](http://dx.doi.org/https://doi.org/ARTN 1152476) Appl. Math. Stat.,* **9,** 1152476.
- [Wang,](#page-7-0) [Z.,](#page-7-0) Bovik, A.C., Sheikh, H.R. & Simoncelli, E.P. 2004. Image quality [assessment:](http://dx.doi.org/https://doi.org/10.1109/Tip.2003.819861) from error visibility to structural similarity, *IEEE Trans. Image Process.,* **13**(4), 600–612.
- [Wei,](#page-1-0) [G.G.,](#page-1-0) Chen, K.J., Zou, R., Song, J.D. & Li, Y. 2022. On the potential of rapid moment magnitude estimation for strong earthquakes in Sichuan-Yunnan Region, China, using real-time CMONOC GNSS observations, *[Seismol.](http://dx.doi.org/https://doi.org/10.1785/0220210210) Res. Lett.,* **93**(5), 2659–2669.
- [Wessel,](#page-15-0) [P.,](#page-15-0) Smith, W.H., Scharroo, R., Luis, J. & Wobbe, F. 2013. Generic mapping tools: improved version released, *EOS, Trans. Am. geophys. Un.,* **94**(45), 409–410.
- [Yu,](#page-10-0) [F.C.,](#page-10-0) Xiu, X.C. & Li, Y.H. 2022. A survey on deep transfer learning and beyond, *[Mathematics,](http://dx.doi.org/https://doi.org/ARTN)* **10**(19), 3619.
- [Yue,](#page-7-0) [H.](#page-7-0) *et al.* 2022. Rupture process of the 2021 M7.4 Maduo earthquake and implication for deformation mode of the Songpan-Ganzi terrane in Tibetan Plateau, *Proc. Natl. [Acad.](http://dx.doi.org/https://doi.org/10.1073/pnas.2116445119) Sci. USA,* **119**(23), e2116445119.
- [Zeiler,](#page-3-0) [M.D.](#page-3-0) & Fergus, R. 2014. Visualizing and understanding convolutional networks, *Computer [Vision—Eccv](http://dx.doi.org/https://doi.org/10.1007/978-3-319-10590-1_53) 2014, Pt I,* **8689,** 818–833.
- [Zhang,J.H.,](#page-0-0) Hao,J.L., Zhao, X., Wang, S.Q., Zhao, L.F., Wang, W.M. & Yao, Z.X. 2016. Restoration of clipped seismic waveforms using projection onto convex sets method, *Sci. [Rep.,](http://dx.doi.org/https://doi.org/ARTN)* **6**(1), 39056.
- [Zhang,](#page-0-0) [X.,](#page-0-0) Zhang,J., Yuan, C.C., Liu, S., Chen, Z.B. & Li, W.P. 2020. Locating induced earthquakes with a network of seismic stations in Oklahoma via a deep learning method, *Sci. [Rep.,](http://dx.doi.org/https://doi.org/ARTN 1941)* **10**(1), 1941.
- [Zhang,](#page-0-0) [X.,](#page-0-0) Zhang, M. & Tian, X. 2021. Real-time earthquake early warning with deep learning: application to the 2016 M 6.0 Central Apennines, Italy earthquake, *[Geophys.](http://dx.doi.org/https://doi.org/ARTN e2020GL089394) Res. Lett.,* **48**(5), 2020GL089394.
- [Zhao,](#page-0-0) [M.,](#page-0-0) Chen, S. & Yuen, D. 2019. Waveform classification and seismic recognition by convolution neural network, *Chin. J. [Geophys.-Chinese](http://dx.doi.org/https://doi.org/10.6038/cjg2019M0151) Edition,* **62**(1), 374–382.
- [Zhao,](#page-0-0) [M.,](#page-0-0) Xiao, Z.W., Zhang, M., Yang, Y., Tang, L. & Chen, S. 2023. DiTingMotion: a deep-learning first-motion-polarity classifier and its application to focal mechanism inversion, *[Front.](http://dx.doi.org/https://doi.org/ARTN 1103914) Earth Sci.,* **11,** 1103914.
- [Zhou](#page-1-0) & Chellappa. 1988. Computation of optical flow using a neural network, in *IEEE 1988 International Conference on Neural Networks,* San Diego, CA, USA, **2,** pp. 71–78.
- [Zhu,](#page-10-0) [J.B.,](#page-10-0) Li, S.L., Li, S.Y., Wei, Y.X. & Song, J.D. 2023. Rapid earthquake magnitude estimation combining a neural network and transfer learning in China: application to the 2022 Lushan M6.1 earthquake, *[Front.](http://dx.doi.org/https://doi.org/ARTN 1070010) Phys.,* **11,** 1070010.
- [Zhu,](#page-0-0) [J.B.,](#page-0-0) Li, S.Y., Song, J.D. & Wang, Y. 2021. Magnitude estimation for earthquake early warning using a deep convolutional neural network, *[Front.](http://dx.doi.org/https://doi.org/ARTN 653226) Earth Sci.,* **9,** 653226.
- [Zhu,](#page-0-0) [W.Q.](#page-0-0) & Beroza, G.C. 2019. PhaseNet: a deep-neural-network-based seismic arrival-time picking method, *[Geophys.](http://dx.doi.org/https://doi.org/10.1093/gji/ggy423) J. Int.,* **216**(1), 261–273.
- [Zhuang,](#page-10-0) [F.Z.,](#page-10-0) Qi, Z.Y., Duan, K.Y., Xi, D.B., Zhu, Y.C., Zhu, H.S., Xiong, H. & He, Q. 2021. A [comprehensive](http://dx.doi.org/https://doi.org/10.1109/Jproc.2020.3004555) survey on transfer learning, *Proc. IEEE,* **109**(1), 43–76.