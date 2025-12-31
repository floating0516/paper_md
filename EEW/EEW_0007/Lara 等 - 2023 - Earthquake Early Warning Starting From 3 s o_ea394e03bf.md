![](_page_0_Picture_1.jpeg)

![](_page_0_Picture_3.jpeg)

## **RESEARCH ARTICLE**

10.1029/2023JB026575

### **Key Points:**

- Earthquake Early Warning System (EEWS) with faster and robust preliminary estimates of magnitude and location to generate a first alert
- First EEWS designed purely with Artificial Intelligence
- Earthquake Early Warning with continuous updates that follow the earthquake source time function

#### **[Supporting Information:](https://doi.org/10.1029/2023JB026575)**

[Supporting Information may be found in](https://doi.org/10.1029/2023JB026575)  [the online version of this article.](https://doi.org/10.1029/2023JB026575)

#### **Correspondence to:**

P. Lara, pablo.elara@ieee.org

#### **Citation:**

Lara, P., Bletery, Q., Ampuero, J.-P., Inza, A., & Tavera, H. (2023). Earthquake Early Warning starting from 3 s of records on a single station with machine learning. *Journal of Geophysical Research: Solid Earth*, *128*, e2023JB026575. [https://doi.](https://doi.org/10.1029/2023JB026575) [org/10.1029/2023JB026575](https://doi.org/10.1029/2023JB026575)

Received 21 FEB 2023 Accepted 22 OCT 2023

#### **Author Contributions:**

Hernando Tavera **Methodology:** Pablo Lara **Resources:** Hernando Tavera **Supervision:** Quentin Bletery, Jean-Paul Ampuero, Adolfo Inza

**Investigation:** Pablo Lara, Quentin Bletery, Jean-Paul Ampuero, Adolfo Inza,

**Writing – original draft:** Pablo Lara **Writing – review & editing:** Quentin Bletery, Jean-Paul Ampuero

#### © 2023. The Authors.

This is an open access article under the terms of the [Creative Commons](http://creativecommons.org/licenses/by/4.0/)  [Attribution](http://creativecommons.org/licenses/by/4.0/) License, which permits use, distribution and reproduction in any medium, provided the original work is properly cited.

# **Earthquake Early Warning Starting From 3 s of Records on a Single Station With Machine Learning**

**Pablo Lara1,2 [,](https://orcid.org/0000-0003-3357-6471) Quentin Bletery<sup>1</sup> [,](https://orcid.org/0000-0002-9796-5487) Jean-Paul Ampuero<sup>1</sup> [,](https://orcid.org/0000-0002-4827-7987) Adolfo Inza2 [,](https://orcid.org/0000-0001-5381-9042) and Hernando Tavera[2](https://orcid.org/0000-0002-0893-3222)**

Université Côte d'Azur, IRD, CNRS, Observatoire de la Côte d'Azur, Géoazur, Valbonne, France, 2 Instituto Geofísico del Perú, Lima, Perú

**Abstract** We introduce the Ensemble Earthquake Early Warning System (E3WS), a set of Machine Learning (ML) algorithms designed to detect, locate, and estimate the magnitude of an earthquake starting from 3 s of *P*-waves recorded by a single station. The system is made of six Ensemble ML algorithms trained on attributes computed from ground acceleration time series in the temporal, spectral, and cepstral domains. The training set comprises data sets from Peru, Chile, Japan, and the STEAD global data set. E3WS consists of three sequential stages: detection, P-phase picking, and source characterization. The latter involves magnitude, epicentral distance, depth, and back azimuth estimation. E3WS achieves an overall success rate in the discrimination between earthquakes and noise of 99.9%, with no false positive (noise mis-classified as earthquakes) and very few false negatives (earthquakes mis-classified as noise). All false negatives correspond to *M* ≤ 4.3 earthquakes, which are unlikely to cause any damage. For P-phase picking, the Mean Absolute Error is 0.14 s, small enough for earthquake early warning purposes. For source characterization, the E3WS estimates are virtually unbiased, have better accuracy for magnitude estimation than existing single-station algorithms, and slightly better accuracy for earthquake location. By updating estimates every second, the approach gives time-dependent magnitude estimates that follow the earthquake source time function. E3WS gives faster estimates than present alert systems relying on multiple stations, providing additional valuable seconds for potential protective actions.

**Plain Language Summary** We designed E3WS, an Earthquake Early Warning System (EEWS) using the first 3 s of seismic waves recorded by a single station. E3WS is the first EEWS entirely made of Artificial Intelligence algorithms. Our results show an improvement in magnitude estimates compared to existing single-station based EEWS, such as Urgent Earthquake Detection and Alarm System and ElarmS, and slightly better localization. In order to track the magnitude of *M* > 7.0 earthquakes, whose source duration is typically longer than 6 s, we test E3WS on large earthquakes in real-time scenarios. E3WS provides time-dependent magnitude estimates that follow the earthquake source time functions. E3WS is highly exportable. Thanks to its simplicity, it can be installed in 32-bit Single Board Computers like a Raspberry Pi 4, and of course in more complex 64-bit processors. E3WS is not only theoretical, it is already running in alpha test mode as the core of the EEWS of Peru in construction. We believe that E3WS will provide valuable seconds to populations living at constant risk, giving the user extra seconds that may give them enough time to "drop, cover, and hold on" or to perform mitigation actions like stopping traffic, stopping elevators or evacuating the ground floor of buildings.

# **1. Introduction**

Today millions of people live at risk from earthquakes and nearly 1 million deaths have been due to earthquakes since 1990 (Pal et al., [2023\)](#page-18-0). Real-time seismic monitoring in strategic areas where large earthquakes are likely to occur opens the possibility of rapidly estimating earthquake parameters that control the potential impact of shaking, such as rupture geometry and dimension, magnitude and hypocenter location. Taking advantage of such estimates and speed-of-light communications, Earthquake Early Warning Systems (EEWS) can generate an alarm before the propagation of the hazardous seismic shaking completes, with the goal to mitigate human and material losses.

An ideal EEWS accurately estimates ground shaking and time of impact in a region soon after an earthquake is detected, then notifies the population or infrastructure at risk with sufficiently long lead time to take protective measures. In a common approach, the magnitude and location of the earthquake are rapidly estimated, then

LARA ET AL. 1 of 19