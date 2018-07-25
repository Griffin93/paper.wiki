# Micro-expression recognition on low-resolution cases 


## Introduction
Facial expressions (FEs) are one of the most important reflection for human emotion information. In recent years, the analysis of FEs has attracted more and more attention in the field of computer vision. Micro-expression (ME) is one of the FEs. MEs are spontaneous, cannot be concealed and are an instinct of human beings. Commonly, the duration of MEs is only from 1/25 to 1/2 second, while the intensity of expression variation is also in a low level, and are part of the psychological stress micro-reactions. Because of the above characteristics, MEs become an important non-verbal behavior that can faithfully express human inner activity. The application of micro-expression analysis is very extensive and has been effectively utilized in national security, the judicial system, clinical diagnosis, public management and auxiliary education. At present, researchers capture a variety of high-quality databases to evaluate recognition algorithms, while also achieve commendable recognition results on high-resolution databases. In the real-world, however, we can only analysis low-quality video sequences from ordinary devices such as surveillance cameras or closed-circuit television. Therefore, it is especially important for MEs analysis in harsh environments.

The main tasks of MEs analysis are spotting and recognition. The spotting is to find the fragments of the ME occurs from the original video sequence and the recognition is to determine the types of ME fragment (e.g., positive, negative and surprise). Because the research in this paper focuses on the recognition part of MEs, so it is assumed that the video clips here are all ME fragments.In recent years, researchers have proposed many reliable methods for spontaneous MEs recognition. Pfister et al. \cite{pfister2011recognising} proposed the first automatic MEs recognition system on spontaneous MEs database, which utilizes TIM to capture the main variation of video sequences, employs LBP-TOP to extract the feature descriptors and MKL/RF for classification. Since then, many researchers have developed various versions and variants of descriptors to improve the ME recognition results \cite{ruiz2013encoding,wang2014micro,wang2014lbp,wang2015efficient,huang2016spontaneous} . Wang et al. \cite{wang2014micro2} employed Tensor Independent Color Space (TICS) to extract discriminative features for recognition. Ngo et al. \cite{le2014spontaneous} proposed the Selective Transfer Machine (STM) for MEs image sequence preprocessing to solve imbalance and different facial morphology in the database. Liong et al. \cite{liong2014subtle} obtained the subtle displacement of the faces within a time interval from optical strain magnitudes and assigned different weights to the local features in order to form a new feature. Oh et al. \cite{oh2015monogenic} obtained multi-scale monogenic signals through the Riesz wavelet transform, and combined the features of magnitude, phase, and orientation for MEs recognition. Huang et al. \cite{huang2015facial,xiaohua2017discriminative} obtained the shape attributes of subjects by the integral projection in the spatiotemporal domain and combined it with the texture information in the spatiotemporal domain to form a new feature, called the spatiotemporal local binary pattern (STLBP). In order to improve the discrimination for MEs, new feature selection method based on Laplacian is proposed, which has better recognition results. Liu et al. \cite{liu2016main} propose the Main Directional Mean Optical-flow ( MDMO) characteristics to deal with video clips of MEs. It simultaneously considers local statistic motion and spatial position information by the use of robust optical flow model. Li et al. \cite{li2017towards} aim to extend Histograms of Oriented Gradients (HOG) and Histograms of Image Gradient Orientation (HIGO) in three orthogonal planes, and proposed HOG-TOP and HIGO-TOP based on the idea of LBP-TOP. Lu et al. \cite{lu2014delaunay} found that the image sequence of MEs was normalized based on Delaunay triangulation in the spatiotemporal domain, and proposed Delaunay-based temporal coding model (DTCM). They used this method to locate important features related to MEs in the spatiotemporal domain and eliminated personal appearance factors that are unrelated to MEs. Xu et al. \cite{xu2017microexpression} used optical flow estimation to made pixel-level alignment in the chosen granularity for the MEs image sequences, and obtained principal optical flow direction, as a more subtle facial dynamic feature description, called the Facial Dynamics Map. 
\begin{figure*}[!ht]
    \centering
    \includegraphics[width=15cm]{1.png}
    \caption{The flowchart of the proposed recognition system.}    % 注释
    \label{fig1}           % 图片编号
\end{figure*}
He et al. \cite{he2017multi} proposed a multi-task mid-level feature learning method for feature extraction, which obtained more discriminative mid-level features with more generalization ability. Some researchers use the recent popular deep learning algorithm to learn deep features for MEs recognition, but the results were far away from satisfactory, the primary reason is that deep learning algorithm requires a lot of training sets, but the scale of the current database is extremely limited \cite{patel2016selective}. However, the performance of the above methods extremely relies on the prerequisite of high-quality face sequences. Once the data used for recognition is not performing well (such as low resolution), the corresponding algorithms proposed in previous experiments will no longer be outstanding, and the recognition results will become worse. In a real environment, for example, a face image typically taken by surveillance cameras tends to occupy only a small portion of the entire video image, ignoring the blurring and noise effects, and the size of facial image cannot have satisfied the requirements of the above article, more importantly, the high-frequency information of the image is usually lost in a low-resolution case \cite{lei2011local}. Therefore, MEs recognition research in low-resolution (LR) cases is very necessary and a big challenge. Many researchers have also noticed the LR facial recognition problem in recent years. Some excellent methods have emerged, which can be roughly divided into two major types \cite{wang2014low}: direct methods and indirect methods. The direct method is mainly resolution-robust feature representation. The indirect method is mainly super-resolution (SR) reconstruction. This paper chooses the mainstream learning-based SR reconstruction method in the indirect method. Its goal is to construct the structural relationship between LR images and high-resolution images by learning. The SMIC database for MEs recognition has a facial resolution of $ 190 \times 230 $ pixels, but the facial resolution is under real conditions $ 50\times50 $ pixels (or lower) is generally. In order to recognize MEs in this situation, we firstly propose a ME recognition framework in the LR environment. The main steps are as follows: Firstly, the LR image is SR reconstructed into a high-resolution (HR) image, and then ME recognition processing for reconstructed images. At the same time, we also evaluate ME recognition results on images of different resolutions in order to investigate the relationship between image resolution and recognition accuracy. Generally, the target of this paper is to make a comprehensive study about the influence of resolution in ME recognition, while also give a framework to deal with ME recognition task in low-quality condition.

The rest of this paper is organized as follows. In Section 2 we describe our MEs recognition framework and related pre-processing. Section 3 presents experimental results and discussions. Conclusions are drawn in Section 4.

## Proposed recognition framework
The LR ME recognition process is similar to the traditional micro-expression recognition, including image pre-processing, feature extraction and classification. It only adds the SR reconstruction after pre-processing, as shown in Fig. \ref{fig1}, and more details of description is as follows:

### Low resolution database
There are many datasets for MEs recognition, such as SMIC \cite{li2013spontaneous} and CASME II \cite{yan2014casme}, but they are high-definition images acquired by professional cameras in specific circumstances, does not belong to LR images. Two pictures in the SMIC and CASME II databases is shown in Fig.\ref{fig2}. According to the strict definition of MEs, the general images randomly obtained don't have the characteristics of MEs, so we use artificial image degradation processing to obtain simulated LR ME images. In the paper \cite{wang2014low}, the LR images are divided into three categories: small size, poor quality, and small size \& poor quality. We choose the third category (small size \& poor quality) which is closer to the fact as the simulated image.
 
\begin{figure}[!ht]% 浮动体环境，
 % [ht]是可选项 h表示的是here在这里插入，t表示的是在页面的顶部插入
\centering
\includegraphics[width=3cm]{2.jpg}
\includegraphics[width=3cm]{3.jpg}
\caption{Two pictures from CASME II and SMIC databases.}
\label{fig2}
\end{figure}

LR images are obtained by blurring, down-sampling, and noise superimposition of HR images \cite{shi2018hallucinating}: $\boldsymbol{L} = \boldsymbol{H}\boldsymbol{B}\boldsymbol{D}+\boldsymbol{
n}$, Where $\boldsymbol{H}$ is HR images, $\boldsymbol{B}$ and $\boldsymbol{D}$ are blurring and down-sampling respectively, $\boldsymbol{n}$ represents the additive noise, and $\boldsymbol{L}$ is LR images,  which is the image we want to reconstruct by SR.

### Image preprocessing
In our proposed framework, the preprocessing mainly includes three steps: face alignment, face segmentation, and Temporal interpolation model (TIM) \cite{zhou2011towards}. There are some unavoidable displacements and changes in the face of the participant when shooting the ME video, or left or right, or large or small. At the same time, ME video clips are composed of different participants, they have different gender, age, and race. Therefore, in order to avoid the interference of the above-mentioned non-expression factors, face alignment and face segmentation are indispensable.

We select a frontal face frame of neutral expression of a certain segment as the standard face \(I_{sta}\), manually locate the pupil, and the Active Shape Model (ASM) was carried out on the standard face for 68 facial landmarks \cite{cootes1995active}. When the additional target is erroneously detected, the landmarks group with the largest distance between any two points is selected as the correct group \(M(I_{sta})\):
\begin{equation}
    \label{eq1}
    \begin{split}
    & L(I_{sta}) = \begin{cases}
    \left \| M_{I_{sta}}(p\pm 68)- M_{I_{sta}}(q\pm 68)\right \|_{2}^{2} & \text{if } n> 68 \\ 
    \left \| M_{I_{sta}}(p)- M_{I_{sta}}(q)\right \|_{2}^{2}& \text{if } n= 68\\
    \end{cases}\\
    & (p,q = 1,2, \cdots ,n.)
    \end{split}
\end{equation}
The standard face and other frames \(I_{i,j}\) are established by the Local Weighted Mean (LWM) \cite{goshtasby1988image} to minimizes non-expressional factors interference, where \(j\) is the \(j\)th frame and \(i\) is the frame number of clip.

In order to solve the problem of different image lengths of video sequences, in \cite{li2017towards} used the TIM algorithm to map all the frames of a sequence onto a curve, sampled the newly synthesized images with a fixed interval, and finally obtain the uniform sequence length. The experimental results show that the algorithm has improved the efficiency and accuracy. Especially, in the case of interpolation is 10 frames, the results even more significant. Figure 3 shows the mapping process of TIM.
\begin{figure}[!ht]% 浮动体环境，
 % [ht]是可选项 h表示的是here在这里插入，t表示的是在页面的顶部插入
\centering
\includegraphics[width=4cm]{4.jpg}
\caption{Graph representation of TIM.}
\label{fig3}
\end{figure}

### Super-resolution Reconstruction
The degradation model for LR image in Section {\em A} provides an idea for reconstruction, the reconstruction is an inverse process by taking $\boldsymbol{L}$ as the known terms to get $\boldsymbol{H}$. However, there are many difficulties in practice, such as: (i) the degenerate model belongs to the nonlinear displacement variable system, the traditional mathematical model can not reconstruct HR image well. (ii) HR face image has the many-to-one relationship with the corresponding LR image in the number of blocks When the face image is divided into blocks, so the weight coefficient in the LR space cannot accurately express the HR space. (iii) the local geometry is inconsistent in LR space and HR space. (iv) the size of LR image blocks is smaller than the number of training samples, thence the weight coefficient is not unique.

In response to the above problems, the paper \cite{shi2018hallucinating} proposed the regularization models in HR feature space. Firstly, in order to avoid local geometric inconsistencies under different resolutions, reconstruction only in HR space. Since the kernel function can effectively obtain the nonlinear similarity of features, the HR blocks are mapped into the infinite-dimensional reproducing kernel Hilbert space (RKHS), so that the HR image blocks are the linear relationship in RKHS. The linear relationship is convenient for calculation while the original space is still non-linear. The regularization term is used in RKHS as the constraint to ensure the consistency of the locality property between the target block and the corresponding training samples. The optimization problem can be expressed as:
\begin{equation}
 \label{eq2} 
 \begin{split}
   & \left\{ \boldsymbol{\omega} _{p}, \boldsymbol{H} \right \} = arg \min_{\boldsymbol{\omega} _{p},\boldsymbol{H}} 
   \left\{ \left \| \boldsymbol{L} -\boldsymbol{HBD} \right \|_{2}^{2}  \right. \\
  & \left.  ~~~\ +\alpha \sum_{p}\left ( \left \| \phi \left ( \boldsymbol{R}_{p}\boldsymbol{H} \right ) -\phi \left ( \boldsymbol{h}_{p}\right )\boldsymbol{\omega} _{p}\right \|_{2}^{2} +\lambda \left \| \boldsymbol{d}_{p} \odot \boldsymbol{\omega} _{p}\right \|_{2}^{2} \right ) \right\} \\
   & ~\ s.t. ~~~\ 1^{T}\omega _{p} = 1,P = 1,2,\cdots ,M
 \end{split}
\end{equation}
where the first item is the reconstruction error, and the other is regularization item. Then, the pixel-based method is proposed considering the fuzzy influence of block-based method on local edge reconstruction. For each pixel of HR image, the local edge details are obtained from the similar structure by regularizing the relationship of neighboring pixels, and the steering kernel is used in this process to estimate the local structure orientation in the neighborhood images. The entire process can be expressed as pixel-based approximation error minimization: $\min \left \|\boldsymbol{H}-\boldsymbol{AH} \right \| _{2}^{2}$ , where matrix $\boldsymbol{A}$ is the regularization of the pixel relationship. Bring this formula into equation \ref{eq2} to get the final optimization function:
\begin{equation}
 \label{eq3} 
 \begin{split}
   & \left\{ \boldsymbol{\omega} _{p}, \boldsymbol{H} \right \} = arg \min_{\boldsymbol{\omega} _{p},\boldsymbol{H}} 
   \left\{ \left \| \boldsymbol{L} -\boldsymbol{HBD} \right \|_{2}^{2}+\eta \left \|\boldsymbol{H}-\boldsymbol{AH}  \right \|_{2}^{2} \right. \\
  & \left.  ~~~\ +\alpha \sum_{p}\left ( \left \| \phi \left ( \boldsymbol{R}_{p}\boldsymbol{H} \right ) -\phi \left ( \boldsymbol{h}_{p}\right )\boldsymbol{\omega} _{p}\right \|_{2}^{2} +\lambda \left \| \boldsymbol{d}_{p} \odot \boldsymbol{\omega} _{p}\right \|_{2}^{2} \right ) \right\} \\
   & ~\ s.t. ~~~\ \textbf{1}^{T}\boldsymbol{\omega} _{p} = 1,P = 1,2,\cdots ,M
 \end{split}
\end{equation}
The reconstructed HR image $\boldsymbol{H}$ can be obtained by optimizing the objective function. Taking into account \ref{eq3} is a nonconvex optimization problem, we can obtains the local optimal solution by iteration.
\subsection{ME Recognition}
The micro-expression recognition is mainly embodied in two parts. As shown in Fig.\ref{fig1}, feature extraction and classification are the most important components. In the previous ME analysis \cite{pfister2011recognising,wang2014micro,wang2014lbp,wang2015efficient,huang2016spontaneous,huang2015facial,xiaohua2017discriminative,li2017towards,he2017multi}, the researchers showed the advantages of LBP-TOP and its variants as feature descriptors, in which we continue to use the wisdom of predecessors.

We first divided the whole picture into blocks(e.g., $ 5\times5 $, $ 8\times8 $), calculated the standardized LBP histogram of each block, and then cascaded all the histograms to obtain the LBP feature vector of the picture. Considering the time dimension in one clip of ME, calculating the LBP feature vector from three different orthogonal planes (XY, XT, and YT planes), and connecting the three vector histograms to form the final LBP-TOP feature description of the clip \cite{zhao2007dynamic}. As shown in Fig.\ref{fig4}.
\begin{figure}[!ht]% 浮动体环境，
 % [ht]是可选项 h表示的是here在这里插入，t表示的是在页面的顶部插入
\centering
\includegraphics[width=8cm]{5.png}
\caption{Feature histogram was extracted from XY plane, XT plane,and YT plane respectively, and finally merged as LBP-TOP histogram.}
\label{fig4}
\end{figure}

In the classification part, we used the linear support vector machine (LSVM) \cite{li2017towards} as the classifier. In order to obtain the best recognition result, we employed the leave-one-subject-out protocol for cross-validation. According to the MEs class provided by the database publisher, we classified SMIC into three categories (positive, negative, and surprised), and CASME II is classified into five categories (happiness, surprise, repression, disgust, and others).
## Experiment and analysis


## References
\begin{thebibliography}{1}  % 参考文献 编号样本

\bibitem{pfister2011recognising} % {引用标志} 文献条目 1
Pfister, Tomas and Li, Xiaobai and Zhao, Guoying and Pietik{\"a}inen, Matti.
\newblock Recognising spontaneous facial micro-expressions.
\newblock In {\em Computer Vision (ICCV), 2011 IEEE International Conference on}, 2011.
% \em 强调，斜体

\bibitem{ruiz2013encoding}  % 2
Ruiz-Hernandez, John A and Pietik{\"a}inen, Matti.
\newblock Encoding local binary patterns using the re-parametrization of the second order gaussian jet.
\newblock In {\em Automatic Face and Gesture Recognition (FG), 2013 10th IEEE International Conference and Workshops on}, 2013.

\bibitem{wang2014micro} % 3
Wang, Su-Jing and Yan, Wen-Jing and Zhao, Guoying and Fu, Xiaolan and Zhou, Chun-Guang.
\newblock Micro-expression recognition using robust principal component analysis and local spatiotemporal directional features.
\newblock In {\em Workshop at the European conference on computer vision}, 2014.

\bibitem{wang2014lbp} % 4
Wang, Yandan and See, John and Phan, Raphael C-W and Oh, Yee-Hui.
\newblock Lbp with six intersection points: Reducing redundant information in lbp-top for micro-expression recognition.
\newblock In {\em Asian Conference on Computer Vision}, 2014.

\bibitem{wang2015efficient} % 5
Wang, Yandan and See, John and Phan, Raphael C-W and Oh, Yee-Hui.
\newblock Efficient spatio-temporal local binary patterns for spontaneous facial micro-expression recognition.
\newblock {\em PloS one}, 10(5): e0124674, 2015.

\bibitem{huang2016spontaneous} % 6
Huang, Xiaohua and Zhao, Guoying and Hong, Xiaopeng and Zheng, Wenming and Pietik{\"a}inen, Matti.
\newblock Spontaneous facial micro-expression analysis using spatiotemporal completed local quantized patterns.
\newblock {\em Neurocomputing}, 175: 564--578, 2016.

\bibitem{wang2014micro2} % 7
Wang, Su-Jing and Yan, Wen-Jing and Li, Xiaobai and Zhao, Guoying and Fu, Xiaolan.
\newblock Micro-expression recognition using dynamic textures on tensor independent color space.
\newblock In {\em 2014 22nd International Conference on Pattern Recognition (ICPR)}, 2014.

\bibitem{le2014spontaneous} % 8
Le Ngo, Anh Cat and Phan, Raphael Chung-Wei and See, John.
\newblock Spontaneous subtle expression recognition: Imbalanced databases and solutions.
\newblock In {\em Asian conference on computer vision}, 2014.

\bibitem{liong2014subtle} % 9
Liong, Sze-Teng and See, John and Phan, Raphael C-W and Le Ngo, Anh Cat and Oh, Yee-Hui and Wong, KokSheik.
\newblock Subtle expression recognition using optical strain weighted features.
\newblock In {\em Asian Conference on Computer Vision}, 2014

\bibitem{oh2015monogenic} % 10
Oh, Yee-Hui and Le Ngo, Anh Cat and See, John and Liong, Sze-Teng and Phan, Raphael C-W and Ling, Huo-Chong.
\newblock Monogenic riesz wavelet representation for micro-expression recognition.
\newblock In {\em Digital Signal Processing (DSP), 2015 IEEE International Conference on}, 2015.

\bibitem{huang2015facial} % 11
Huang, Xiaohua and Wang, Su-Jing and Zhao, Guoying and Pietik{\"a}inen, Matti.
\newblock Facial micro-expression recognition using spatiotemporal local binary pattern with integral projection.
\newblock In {\em Proceedings of the IEEE international conference on computer vision workshops}, 2015.

\bibitem{xiaohua2017discriminative} % 12
Xiaohua, Huang and Wang, Su-Jing and Liu, Xin and Zhao, Guoying and Feng, Xiaoyi and Pietik{\"a}inen, Matti.
\newblock Discriminative spatiotemporal local binary pattern with revisited integral projection for spontaneous facial micro-expression recognition.
\newblock {\em IEEE Transactions on Affective Computing}, PP(99): 1--1, 2017.

\bibitem{liu2016main} % 13
Liu, Yong-Jin and Zhang, Jin-Kai and Yan, Wen-Jing and Wang, Su-Jing and Zhao, Guoying and Fu, Xiaolan.
\newblock A main directional mean optical flow feature for spontaneous micro-expression recognition.
\newblock {\em IEEE Transactions on Affective Computing}, 7(4): 299--310, 2016.

\bibitem{li2017towards} % 14
Li, Xiaobai and Xiaopeng, HONG and Moilanen, Antti and Huang, Xiaohua and Pfister, Tomas and Zhao, Guoying and Pietik{\"a}inen, Matti.
\newblock Towards reading hidden emotions: A comparative study of spontaneous micro-expression spotting and recognition methods.
\newblock {\em IEEE Transactions on Affective Computing}, PP(99): 1--1, 2017

\bibitem{lu2014delaunay} % 15
Lu, Zhaoyu and Luo, Ziqi and Zheng, Huicheng and Chen, Jikai and Li, Weihong.
\newblock A Delaunay-based temporal coding model for micro-expression recognition.
\newblock In {\em Asian conference on computer vision}, 2014.

\bibitem{xu2017microexpression} % 16
Xu, Feng and Zhang, Junping and Wang, James Z.
\newblock Microexpression identification and categorization using a facial dynamics map.
\newblock {\em IEEE Transactions on Affective Computing}, 8(2): 254--267, 2017.

\bibitem{he2017multi} % 17
He, Jiachi and Hu, Jian-Fang and Lu, Xi and Zheng, Wei-Shi.
\newblock Multi-task mid-level feature learning for micro-expression recognition.
\newblock {\em Pattern Recognition}, 66: 44--52, 2017.

\bibitem{patel2016selective} % 18
Patel, Devangini and Hong, Xiaopeng and Zhao, Guoying.
\newblock Selective deep features for micro-expression recognition.
\newblock In {\em Pattern Recognition (ICPR), 2016 23rd International Conference on}, 2016.

\bibitem{lei2011local} % 19
Lei, Zhen and Ahonen, Timo and Pietik{\"a}inen, Matti and Li, Stan Z.
\newblock Local frequency descriptor for low-resolution face recognition.
\newblock In {\em Automatic Face \& Gesture Recognition and Workshops (FG 2011), 2011 IEEE International Conference on}, 2011.

\bibitem{wang2014low} % 20
Wang, Zhifei and Miao, Zhenjiang and Wu, QM Jonathan and Wan, Yanli and Tang, Zhen.
\newblock Low-resolution face recognition: a review.
\newblock {\em The Visual Computer}, 30(4): 359--386, 2014.

\bibitem{li2013spontaneous} % 21
Li, Xiaobai and Pfister, Tomas and Huang, Xiaohua and Zhao, Guoying and Pietik{\"a}inen, Matti.
\newblock A spontaneous micro-expression database: Inducement, collection and baseline.
\newblock In {\em Automatic face and gesture recognition (fg), 2013 10th ieee international conference and workshops on}, 2013.

\bibitem{yan2014casme} % 22
Yan, Wen-Jing and Li, Xiaobai and Wang, Su-Jing and Zhao, Guoying and Liu, Yong-Jin and Chen, Yu-Hsin and Fu, Xiaolan.
\newblock CASME II: An improved spontaneous micro-expression database and the baseline evaluation.
\newblock {\em PloS one}, 9(1): e86041, 2014.

\bibitem{shi2018hallucinating} % 23
Shi, Jingang and Liu, Xin and Zong, Yuan and Qi, Chun and Zhao, Guoying.
\newblock Hallucinating Face Image by Regularization Models in High-Resolution Feature Space.
\newblock {\em IEEE Transactions on Image Processing}, 27(6): 2980--2995, 2018.


\bibitem{zhou2011towards} % 24
Zhou, Ziheng and Zhao, Guoying and Pietik{\"a}inen, Matti.
\newblock Towards a practical lipreading system.
\newblock In {\em Computer Vision and Pattern Recognition (CVPR), 2011 IEEE Conference on}, 2011.

\bibitem{cootes1995active} % 25
Cootes, Timothy F and Taylor, Christopher J and Cooper, David H and Graham, Jim.
\newblock Active shape models-their training and application.
\newblock {\em Computer vision and image understanding}, 61(1): 38--59, 1995.

\bibitem{goshtasby1988image} % 26
Goshtasby, Ardeshir.
\newblock Image registration by local approximation methods.
\newblock {\em Image and Vision Computing}, 6(4): 255--261, 1988.

\bibitem{zhao2007dynamic} % 27
Zhao, Guoying and Pietik{\"a}inen, Matti.
\newblock Dynamic texture recognition using local binary patterns with an application to facial expressions.
\newblock {\em IEEE transactions on pattern analysis and machine intelligence}, 29(6): 915--928, 2007.



\end{thebibliography} % 参考文献结束

\end{document}  % 源文件结束

