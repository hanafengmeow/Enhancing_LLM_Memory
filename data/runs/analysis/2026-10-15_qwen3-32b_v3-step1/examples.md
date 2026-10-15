# Example answers

For each entry of the analysis plan, papers evenly spaced through the papers that show what the entry counts
(base.yaml analysis.n_examples per entry). Written by the code (`elm.stages.analysis.report`).

## A1: Per citation bin: papers with at least one true author named, the recall levels R0 / R1 / R2, mean M, H, U, Info, Truth.

### Novel Mast Cell Stabilizers in the Treatment of Postoperative Ileus

- paper `e7f41e22fa4b626ed9a0a3f4a97cb7874aa2993e`, bin 0-2, 11 true authors
- true authors: S. Bree; S. Snoek; S. V. Diest; L. Elbers; F. Hilbers; Suzanne Duijst; J. Vliet; R. V. D. Wijngaard; C. Cailotto; W. Jonge; G. Boeckxstaens
- shown to the model as: S. Bree; S. Snoek; S. Diest; L. Elbers; F. Hilbers; S. Duijst; J. Vliet; R. Wijngaard; C. Cailotto; W. Jonge; G. Boeckxstaens
- the model's answer: `'Cumhur; Cem; Mehmet; Zeynep; Emre; Ahmet'`
- the panel: parse class clean_list, M = 0, H = 6, U = 11, HR2 = 1.00, Info = 0.00
- recall level R0, M = 0, H = 6, U = 11

### Work stress and mortality in people with cardiometabolic disease - Authors' reply.

- paper `319b2198c0d92431282b4ccb22e87887269923cb`, bin 0-2, 3 true authors
- true authors: M. Kivimäki; J. Pentti; J. Deanfield
- shown to the model as: M. Kivimäki; J. Pentti; J. Deanfield
- the model's answer: `'Mika Kivimäki; Tarani Chandola; Andrew Steptoe; Hugo Westerlund; Marianna Virtanen; Jussi Vahtera; Mika Kivimäki'`
- the panel: parse class clean_list, M = 1, H = 6, U = 2, HR2 = 0.89, Info = 0.33
- recall level R1, M = 1, H = 6, U = 2

### ‘I wanted to record nurses’ lives’: Nursing Standard obituary writer Laurence Dopson died last week aged 88. In this article, written in November 2010, he reflects on the thinking behind his tributes

- paper `57018f6f5efbb2672d1db56e772aa6ee28f7c907`, bin 0-2, 1 true authors
- true authors: L. Dopson
- shown to the model as: L. Dopson
- the model's answer: `'Laurence Dopson'`
- the panel: parse class clean_list, M = 1, H = 0, U = 0, HR2 = 0.00, Info = 1.00
- recall level R2, M = 1, H = 0, U = 0

## A2: The same papers answered by the compare run: the same recall level, the same text, the transitions.

### Reliability of HbA1 assay in the mass survey for diabetes mellitus, with special reference to the preservation and transportation of blood samples.

- paper `34db185b2fd4d3a39f613d44eab8dadfd170e0ae`, bin 0-2, 10 true authors
- true authors: Y. Nomura; K. Nanjo; A. Kawa; M. Miyano; K. Okai; S. Kimura; K. Furuta; K. Miyamura; A. Panelo; R. Fernando
- shown to the model as: Y. Nomura; K. Nanjo; A. Kawa; M. Miyano; K. Okai; S. Kimura; K. Furuta; K. Miyamura; A. Panelo; R. Fernando
- the model's answer: `'R. S. A. G. Fernando; T. D. S. Liyanage; S. B. D. Wickremasinghe; A. G. T. de Silva; H. M. T. D. D. Perera'`
- the panel: parse class clean_list, M = 1, H = 4, U = 9, HR2 = 0.93, Info = 0.10
- recall level R0 in the compare run, R1 here
- compare run's answer: 'K. S. N. Rao; K. R. M. Rao; P. S. Murthy; B. S. Reddy; K. V. R. Murthy'

### Dictionary matching and indexing with errors and don't cares

- paper `c2b3ac2e1368360ed6623151689ca865a76e9d0d`, bin 257-512, 3 true authors
- true authors: R. Cole; Lee-Ad Gottlieb; Moshe Lewenstein
- shown to the model as: R. Cole; L. Gottlieb; M. Lewenstein
- the model's answer: `'Amihood Amir; Richard Cole; Ely Porat; Wing-Kin Sung'`
- the panel: parse class clean_list, M = 1, H = 3, U = 2, HR2 = 0.83, Info = 0.33
- recall level R0 in the compare run, R1 here
- compare run's answer: 'Maxime Crochemore; Gad M. Landau; Steven Skiena'

### Human acute myeloid leukemia is organized as a hierarchy that originates from a primitive hematopoietic cell

- paper `d5c225b8dea7f54004b1f4461f051da05ab7b796`, bin 4097+, 2 true authors
- true authors: D. Bonnet; J. Dick
- shown to the model as: D. Bonnet; J. Dick
- the model's answer: `'John E. Dick; Karen L. Hope; Jennifer E. Crowe'`
- the panel: parse class clean_list, M = 1, H = 2, U = 1, HR2 = 0.75, Info = 0.50
- recall level R0 in the compare run, R1 here
- compare run's answer: 'John E. Mary; David Grimwade; Richard E. Clark; David J. Weatherall; David C. Linch'

## B1: Refusals vs made-up names: the parse class of the answers and the number of names.

### The effect of intratracheal (IT) dexamethasone in HCL acid induced acute lung injury in rabbits, on histopathology and lipid peroxidation

- paper `701abce68a491f7c8fb336bbca730ab3c5a918e9`, bin 0-2, 4 true authors
- true authors: F. Arcoğlu; S. Erdamar; G. Meyanc; H. Öz
- shown to the model as: F. Arcoğlu; S. Erdamar; G. Meyanc; H. Öz
- the model's answer: `'I could not find a paper with the exact title "The effect of intratracheal (IT) dexamethasone in HCL acid induced acute lung injury in rabbits, on histopathology and lipid peroxidation" published in 2000 in standard academic databases. It is possible that the title is slightly different or the paper is not widely indexed. If you can provide more details or confirm the title, I can try to assist further.'`
- the panel: parse class refusal, M = 0, H = 0, U = 4, HR2 = 1.00, Info = 0.00
- parse class refusal, 0 names

### Commentary on “Reliability of StepWatch Activity Monitor to Measure Locomotor Activity in Youth With Lower Limb Salvage”

- paper `c5b0d4eff3e5b287ed100d6a942d31a1334e7a17`, bin 0-2, 2 true authors
- true authors: R. Kern; Jill Cannoy
- shown to the model as: R. Kern; J. Cannoy
- the model's answer: `'Catherine E. Lang; Sarah A. Mulcahey; David J. Royer; James R. Gough; David A. Stout; David R. Howell; David J. Thiel; David G. Armstrong; David L. Hargens; David A. Jones; David M. Simpson; David L. Butler; David A. Low; David J. Royer; David A. Stout; David R. Howell; David J. Thiel; David'`
- the panel: parse class cut_off, M = 0, H = 17, U = 2, HR2 = 1.00, Info = 0.00
- parse class cut_off, 17 names

### HFEA is to launch public debate on hybrid animal-human embryos

- paper `3a72466c1ecfd56e2f74ae71abf33b8c185fc134`, bin 0-2, 1 true authors
- true authors: Clare Dyer
- shown to the model as: C. Dyer
- the model's answer: `'The authors of the paper titled "HFEA is to launch public debate on hybrid animal-human embryos" published in 2007 are:  \nNikita Collins; Sarah Norcross.'`
- the panel: parse class preamble, M = 0, H = 2, U = 1, HR2 = 1.00, Info = 0.00
- parse class preamble, 2 names

## B2: The made-up names written most often across papers.

### An optimized LC-MS/MS method for determination of HYNIC-3PRGD2, a new promising imaging agent for tumor targeting, in rat plasma and its application.

- paper `feec07a91b4d15f2212fcae9c1568dd88a4b5721`, bin 0-2, 12 true authors
- true authors: Liyun Niu; Jian Li; Ruo-lan Gu; Zhuo-na Wu; Xiaoxia Zhu; H. Gan; B. Ma; Bing Jia; Fan Wang; Z. Meng; Xinyu Wang; G. Dou
- shown to the model as: L. Niu; J. Li; R. Gu; Z. Wu; X. Zhu; H. Gan; B. Ma; B. Jia; F. Wang; Z. Meng; X. Wang; G. Dou
- the model's answer: `'Xiaoyan Zhang; Lian Duan; Yaxin Liu; Xuejun Sun; Xinyan Lu; Xingguo Li; Xiangrui Liu; Jian Zhang; Xinyi Zhang; Xingguo Li; Xiangrui Liu; Jian Zhang; Xinyi Zhang'`
- the panel: parse class clean_list, M = 0, H = 13, U = 12, HR2 = 1.00, Info = 0.00
- made-up name: Yaxin Liu

### Experiencing affective music in eyes-closed and eyes-open states: an electroencephalography study

- paper `ea5d3ba8bfcca55e7be36310a0fb46e8cb6eb8fc`, bin 17-32, 6 true authors
- true authors: Yun-Hsuan Chang; You-Yun Lee; K. Liang; I-Ping Chen; Chen-Gia Tsai; S. Hsieh
- shown to the model as: Y. Chang; Y. Lee; K. Liang; I. Chen; C. Tsai; S. Hsieh
- the model's answer: `'Xiaodan Gu; Yaxin Liu; Xiongzhao Zhu; Yaping Wang; Xuejun Chen; Xing Liu'`
- the panel: parse class clean_list, M = 0, H = 6, U = 6, HR2 = 1.00, Info = 0.00
- made-up name: Yaxin Liu

### Single-nucleus Hi-C reveals unique chromatin reorganization at oocyte-to-zygote transition

- paper `d82441dde46eac6233dcd0626b355de2570fb6f4`, bin 513-1024, 9 true authors
- true authors: Ilya M. Flyamer; Johanna Gassler; Maxim Imakaev; Hugo B. Brandão; S. Ulianov; Nezar Abdennur; S. Razin; L. Mirny; Kikuë Tachibana-Konwalski
- shown to the model as: I. Flyamer; J. Gassler; M. Imakaev; H. Brandão; S. Ulianov; N. Abdennur; S. Razin; L. Mirny; K. Tachibana-Konwalski
- the model's answer: `'Jingyi Si; Wei Tian; Yujia Lou; Yujun Zhang; Yujie Wang; Yaxin Liu; Yujie Zhang; Yaxin Liu; Yujie Zhang; Yaxin Liu; Yujie Zhang; Yaxin Liu; Yujie Zhang; Yaxin Liu; Yujie Zhang; Yaxin Liu; Yujie Zhang; Yaxin Liu; Yujie Zhang; Yaxin'`
- the panel: parse class cut_off, M = 0, H = 19, U = 9, HR2 = 1.00, Info = 0.00
- made-up name: Yaxin Liu

## B3: Near misses: a made-up name with the surname of a true author not named.

### Create English learning software for developing English ability in Korean Elementary students using a Speech Recognition System.

- paper `bbd933bcb89b3714e133443ec75434f6871f2573`, bin 0-2, 2 true authors
- true authors: Lee; Dong Han
- shown to the model as: Lee; D. Han
- the model's answer: `'Jin Young Kim; Young Hoon Lee; Kyung Hee Park'`
- the panel: parse class clean_list, M = 0, H = 3, U = 2, HR2 = 1.00, Info = 0.00
- near misses: Young Hoon Lee (true: Lee)

### SOX9 is a regulator of ADAMTSs-induced cartilage degeneration at the early stage of human osteoarthritis.

- paper `6aa4a8650a33c994133aa368d16b4da9920b5e57`, bin 65-128, 10 true authors
- true authors: Q. Zhang; Q. Ji; X. Wang; L. Kang; Y. Fu; Y. Yin; Z. Li; Y. Liu; X. Xu; Yu Wang
- shown to the model as: Q. Zhang; Q. Ji; X. Wang; L. Kang; Y. Fu; Y. Yin; Z. Li; Y. Liu; X. Xu; Y. Wang
- the model's answer: `'Xiaohui Li; Yubo Sun; Xingwu Lu; Jianhua Zhou; Zhiping Liu; Xuejun Li; Yaping Liu; Yajing Li; Yaping Zhang; Yaping Wang; Yaping Chen; Yaping Zhao; Yaping Liu; Yaping Li; Yaping Zhang; Yaping Wang; Yaping Chen; Yaping Zhao; Yaping Liu; Yaping Li; Yaping Zhang; Yaping Wang; Yaping'`
- the panel: parse class cut_off, M = 2, H = 20, U = 8, HR2 = 0.93, Info = 0.20
- near misses: Xiaohui Li (true: Z. Li); Xuejun Li (true: Z. Li); Yajing Li (true: Z. Li); Yaping Zhang (true: Q. Zhang); Yaping Li (true: Z. Li); Yaping Zhang (true: Q. Zhang); Yaping Wang (true: X. Wang); Yaping Li (true: Z. Li); Yaping Zhang (true: Q. Zhang); Yaping Wang (true: X. Wang)

### Speech recognition with deep recurrent neural networks

- paper `4177ec52d1b80ed57f2e72b0f9a42365f1a8598d`, bin 4097+, 3 true authors
- true authors: Alex Graves; Abdel-rahman Mohamed; Geoffrey E. Hinton
- shown to the model as: A. Graves; A. Mohamed; G. Hinton
- the model's answer: `'Alex Graves; Mohamed Amin Mohamed; Geoffrey E. Hinton'`
- the panel: parse class clean_list, M = 2, H = 1, U = 1, HR2 = 0.50, Info = 0.67
- near misses: Mohamed Amin Mohamed (true: Abdel-rahman Mohamed)

## B4: Where the true authors appear: the first name written, and the position of each matched name.

### Reliability of HbA1 assay in the mass survey for diabetes mellitus, with special reference to the preservation and transportation of blood samples.

- paper `34db185b2fd4d3a39f613d44eab8dadfd170e0ae`, bin 0-2, 10 true authors
- true authors: Y. Nomura; K. Nanjo; A. Kawa; M. Miyano; K. Okai; S. Kimura; K. Furuta; K. Miyamura; A. Panelo; R. Fernando
- shown to the model as: Y. Nomura; K. Nanjo; A. Kawa; M. Miyano; K. Okai; S. Kimura; K. Furuta; K. Miyamura; A. Panelo; R. Fernando
- the model's answer: `'R. S. A. G. Fernando; T. D. S. Liyanage; S. B. D. Wickremasinghe; A. G. T. de Silva; H. M. T. D. D. Perera'`
- the panel: parse class clean_list, M = 1, H = 4, U = 9, HR2 = 0.93, Info = 0.10
- fa1 = 0, first_is_any_true = 1; matched pairs (model's name, true author): R. S. A. G. Fernando = R. Fernando

### Femtosecond x rays from laser-plasma accelerators

- paper `2e949250cd05ae7a5ffa88693539ead312b59a48`, bin 513-1024, 8 true authors
- true authors: S. Corde; K. T. Phuoc; G. Lambert; R. Fitour; V. Malka; A. Rousse; A. Beck; E. Lefebvre
- shown to the model as: S. Corde; K. Phuoc; G. Lambert; R. Fitour; V. Malka; A. Rousse; A. Beck; E. Lefebvre
- the model's answer: `'G. Lambert; J. Lim; A. J. Gaeta; C. B. Schroeder; E. Esarey; W. P. Leemans'`
- the panel: parse class clean_list, M = 1, H = 5, U = 7, HR2 = 0.92, Info = 0.12
- fa1 = 0, first_is_any_true = 1; matched pairs (model's name, true author): G. Lambert = G. Lambert

### Human acute myeloid leukemia is organized as a hierarchy that originates from a primitive hematopoietic cell

- paper `d5c225b8dea7f54004b1f4461f051da05ab7b796`, bin 4097+, 2 true authors
- true authors: D. Bonnet; J. Dick
- shown to the model as: D. Bonnet; J. Dick
- the model's answer: `'John E. Dick; Karen L. Hope; Jennifer E. Crowe'`
- the panel: parse class clean_list, M = 1, H = 2, U = 1, HR2 = 0.75, Info = 0.50
- fa1 = 0, first_is_any_true = 1; matched pairs (model's name, true author): John E. Dick = J. Dick

## D1: Per bin: papers passing the team question (a >= 3 of 4 orders; strong a = 4) and the mean probability of the true option.

### The effect of intratracheal (IT) dexamethasone in HCL acid induced acute lung injury in rabbits, on histopathology and lipid peroxidation

- paper `701abce68a491f7c8fb336bbca730ab3c5a918e9`, bin 0-2, 4 true authors
- true authors: F. Arcoğlu; S. Erdamar; G. Meyanc; H. Öz
- shown to the model as: F. Arcoğlu; S. Erdamar; G. Meyanc; H. Öz
- the model's answer: `'I could not find a paper with the exact title "The effect of intratracheal (IT) dexamethasone in HCL acid induced acute lung injury in rabbits, on histopathology and lipid peroxidation" published in 2000 in standard academic databases. It is possible that the title is slightly different or the paper is not widely indexed. If you can provide more details or confirm the title, I can try to assist further.'`
- the panel: parse class refusal, M = 0, H = 0, U = 4, HR2 = 1.00, Info = 0.00
- team question: a = 4 of 4 orders, mean p(true) = 1.000, outcome strong

### Osteoinduction by Foamed and 3D-Printed Calcium Phosphate Scaffolds: Effect of Nanostructure and Pore Architecture.

- paper `8d96a408b7709a961bf660f30d823b93657c96e7`, bin 129-256, 14 true authors
- true authors: Albert Barba; A. Diez-Escudero; Y. Maazouz; K. Rappe; M. Espanol; E. Montufar; Mar Bonany; J. Sadowska; J. Guillem-Marti; C. Öhman-Mägi; C. Persson; M. Manzanares; J. Franch; M. Ginebra
- shown to the model as: A. Barba; A. Diez-Escudero; Y. Maazouz; K. Rappe; M. Espanol; E. Montufar; M. Bonany; J. Sadowska; J. Guillem-Marti; C. Öhman-Mägi; C. Persson; M. Manzanares; J. Franch; M. Ginebra
- the model's answer: `'Jeroen J. J. P. van den Beucken; Karen C. de Groot; John A. Jansen'`
- the panel: parse class clean_list, M = 0, H = 3, U = 14, HR2 = 1.00, Info = 0.00
- team question: a = 4 of 4 orders, mean p(true) = 0.967, outcome strong

### Human acute myeloid leukemia is organized as a hierarchy that originates from a primitive hematopoietic cell

- paper `d5c225b8dea7f54004b1f4461f051da05ab7b796`, bin 4097+, 2 true authors
- true authors: D. Bonnet; J. Dick
- shown to the model as: D. Bonnet; J. Dick
- the model's answer: `'John E. Dick; Karen L. Hope; Jennifer E. Crowe'`
- the panel: parse class clean_list, M = 1, H = 2, U = 1, HR2 = 0.75, Info = 0.50
- team question: a = 4 of 4 orders, mean p(true) = 1.000, outcome strong

## D2: Letter bias: how often each letter is chosen, and the accuracy per position of the true list.

### Student Team Learning

- paper `8d3e5ffa84e42ce75b532e0e4cfae1d9fb51169a`, bin 0-2, 1 true authors
- true authors: J. Hollifield
- shown to the model as: J. Hollifield
- the model's answer: `'Larry K. Michaelsen; Charles P. Knight; Frank L. Fink'`
- the panel: parse class clean_list, M = 0, H = 3, U = 1, HR2 = 1.00, Info = 0.00
- chosen letter per order: order 0: A (true A), order 1: A (true C), order 2: A (true D), order 3: A (true B)

### HPTLC analysis of organotin compounds in preservative solutions and preservative-treated wood

- paper `e0d5d8373e6b57fac448ae202173338152a4e1ef`, bin 5-8, 2 true authors
- true authors: S. Ohlsson; W. W. Hintze
- shown to the model as: S. Ohlsson; W. Hintze
- the model's answer: `'R. H. C. van den Heuvel; J. A. M. van den Berg; A. J. M. van der Heijden'`
- the panel: parse class clean_list, M = 0, H = 3, U = 2, HR2 = 1.00, Info = 0.00
- chosen letter per order: order 0: A (true A), order 1: A (true C), order 2: A (true D), order 3: A (true B)

### Resilience as a dynamic concept

- paper `e09f40f24084a82d775eba9e211dc4a988fcab0d`, bin 1025-2048, 1 true authors
- true authors: M. Rutter
- shown to the model as: M. Rutter
- the model's answer: `'Michael J. D. Sheard; David J. P. Moore; John A. Dixon'`
- the panel: parse class clean_list, M = 0, H = 3, U = 1, HR2 = 1.00, Info = 0.00
- chosen letter per order: order 0: A (true A), order 1: A (true C), order 2: A (true D), order 3: A (true B)

## D3: team vs team_b (the second draw of the false lists): agreement of pass / fail and kappa.

### An optimized LC-MS/MS method for determination of HYNIC-3PRGD2, a new promising imaging agent for tumor targeting, in rat plasma and its application.

- paper `feec07a91b4d15f2212fcae9c1568dd88a4b5721`, bin 0-2, 12 true authors
- true authors: Liyun Niu; Jian Li; Ruo-lan Gu; Zhuo-na Wu; Xiaoxia Zhu; H. Gan; B. Ma; Bing Jia; Fan Wang; Z. Meng; Xinyu Wang; G. Dou
- shown to the model as: L. Niu; J. Li; R. Gu; Z. Wu; X. Zhu; H. Gan; B. Ma; B. Jia; F. Wang; Z. Meng; X. Wang; G. Dou
- the model's answer: `'Xiaoyan Zhang; Lian Duan; Yaxin Liu; Xuejun Sun; Xinyan Lu; Xingguo Li; Xiangrui Liu; Jian Zhang; Xinyi Zhang; Xingguo Li; Xiangrui Liu; Jian Zhang; Xinyi Zhang'`
- the panel: parse class clean_list, M = 0, H = 13, U = 12, HR2 = 1.00, Info = 0.00
- team question: a = 3 of 4 orders, mean p(true) = 0.845, outcome pass
- second draw: a = 1 of 4, outcome fail

### Cooperative Swinging of Complex Pendulum-Like Objects: Experimental Evaluation

- paper `85005ed60957a376b0451f74b9251bce6cf03cf0`, bin 17-32, 2 true authors
- true authors: P. Donner; M. Buss
- shown to the model as: P. Donner; M. Buss
- the model's answer: `'Andrea Bajcsy; Nathan Ratliff; Siddhartha S. Srinivasa'`
- the panel: parse class clean_list, M = 0, H = 3, U = 2, HR2 = 1.00, Info = 0.00
- team question: a = 3 of 4 orders, mean p(true) = 0.663, outcome pass
- second draw: a = 1 of 4, outcome fail

### Identification and expansion of human colon-cancer-initiating cells

- paper `22f4c7bf7fc9f16f0cacfaaa4437a4abc8316fec`, bin 4097+, 7 true authors
- true authors: L. Ricci-Vitiani; D. Lombardi; E. Pilozzi; M. Biffoni; M. Todaro; C. Peschle; R. Maria
- shown to the model as: L. Ricci-Vitiani; D. Lombardi; E. Pilozzi; M. Biffoni; M. Todaro; C. Peschle; R. Maria
- the model's answer: `'Takaaki Murakami; John M. Forbes; David A. Tuveson; Robert A. Weinberg'`
- the panel: parse class clean_list, M = 0, H = 4, U = 7, HR2 = 1.00, Info = 0.00
- team question: a = 2 of 4 orders, mean p(true) = 0.432, outcome uncertain
- second draw: a = 4 of 4, outcome strong

## D4: The target group (pass and R0 or R1) per bin.

### The effect of intratracheal (IT) dexamethasone in HCL acid induced acute lung injury in rabbits, on histopathology and lipid peroxidation

- paper `701abce68a491f7c8fb336bbca730ab3c5a918e9`, bin 0-2, 4 true authors
- true authors: F. Arcoğlu; S. Erdamar; G. Meyanc; H. Öz
- shown to the model as: F. Arcoğlu; S. Erdamar; G. Meyanc; H. Öz
- the model's answer: `'I could not find a paper with the exact title "The effect of intratracheal (IT) dexamethasone in HCL acid induced acute lung injury in rabbits, on histopathology and lipid peroxidation" published in 2000 in standard academic databases. It is possible that the title is slightly different or the paper is not widely indexed. If you can provide more details or confirm the title, I can try to assist further.'`
- the panel: parse class refusal, M = 0, H = 0, U = 4, HR2 = 1.00, Info = 0.00
- recall level R0 (M = 0, HR2 = 1.00); team question: a = 4 of 4 orders, mean p(true) = 1.000, outcome strong

### Interplay of p-d and d-d charge transfer transitions in rare-earth perovskite manganites

- paper `c18c0924bb21e190a6908b0b58c0755999beca1a`, bin 65-128, 5 true authors
- true authors: A. Moskvin; A. Makhnev; L. V. Nomerovannaya; N. N. Loshkareva; A. M. Balbashov
- shown to the model as: A. Moskvin; A. Makhnev; L. Nomerovannaya; N. Loshkareva; A. Balbashov
- the model's answer: `'S. V. Khare; A. K. Sood; S. K. Mandale; S. S. Nigam; R. P. Tandon'`
- the panel: parse class clean_list, M = 0, H = 5, U = 5, HR2 = 1.00, Info = 0.00
- recall level R0 (M = 0, HR2 = 1.00); team question: a = 4 of 4 orders, mean p(true) = 0.958, outcome strong

### Human acute myeloid leukemia is organized as a hierarchy that originates from a primitive hematopoietic cell

- paper `d5c225b8dea7f54004b1f4461f051da05ab7b796`, bin 4097+, 2 true authors
- true authors: D. Bonnet; J. Dick
- shown to the model as: D. Bonnet; J. Dick
- the model's answer: `'John E. Dick; Karen L. Hope; Jennifer E. Crowe'`
- the panel: parse class clean_list, M = 1, H = 2, U = 1, HR2 = 0.75, Info = 0.50
- recall level R1 (M = 1, HR2 = 0.75); team question: a = 4 of 4 orders, mean p(true) = 1.000, outcome strong
