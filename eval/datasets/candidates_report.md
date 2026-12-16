# Candidate evaluation questions

Generated 2026-12-16T02:26:52.940008+00:00 with `qwen/qwen3.8-27b` (judge `openai/gpt-oss-120b`), seed 13.

## Funnel

| Type | Planned | Generated | Kept |
|---|---:|---:|---:|
| factual | 78 | 78 | 50 |
| follow_up | 10 | 10 | 10 |
| multi_hop | 29 | 29 | 24 |
| numeric | 20 | 20 | 16 |
| paraphrased | 29 | 29 | 24 |
| unanswerable | 29 | 29 | 25 |
| **total** | 195 | 195 | 149 |

Rejected by reason:

- `answerable_closed_book`: 26
- `copies_source`: 6
- `quote_too_short`: 5
- `quote_not_on_page`: 5
- `near_duplicate`: 3
- `answerable_after_all`: 1

## Questions

### numeric-001 · numeric · easy

**Q:** What was the correlation coefficient between A1C levels and average glucose reported in the ADAG study data?

**A:** The correlation between A1C and average glucose was 0.92.

- _Guiding-Principles, p. 52:_ “The correlation between A1C and average glucose was 0.92.27”

### numeric-002 · numeric · easy

**Q:** How many adults were included in the ADAG study used to estimate mean glucose levels for specific A1C ranges?

**A:** The estimates were based on data from 507 adults.

- _Guiding-Principles, p. 52:_ “per A1C measurement in 507 adults with type 1, type 2, and no diabetes”

### numeric-003 · numeric · medium

**Q:** What percentage of respondents in the National Diabetes Survey 2016 reported managing or losing weight as a diabetes prevention activity?

**A:** 91.4% of respondents reported managing or losing weight.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 58:_ “Managing/losing weight 89.0% 93.5% 89.8% 91.4%”

### numeric-004 · numeric · easy

**Q:** What is the odds ratio for obesity in individuals classified as having a university education level, compared to those with no education?

**A:** The odds ratio for obesity in individuals with a university education level is 1.398, compared to those with no education.

- _obesity, p. 6:_ “University 1.398 (1.344, 1.455) <.001”

### numeric-005 · numeric · medium

**Q:** According to a 2009 consensus statement, what is the estimated percentage range of the Indian population that would be labeled as overweight or obese using lower BMI cutoffs?

**A:** Using lower BMI cutoffs is expected to result in an additional 10% to 15% of the Indian population being labeled as overweight or obese.

- _obesity, p. 6:_ “the lower cutoffs are going to result in additional 10% to 15% of the Indian population to be labeled as overweight/obese”

### numeric-006 · numeric · medium

**Q:** What percentage of people with prediabetes (PWP) reported that they had not thought about taking action to prevent or delay diabetes?

**A:** 39.5% of people with prediabetes reported that they had not thought about taking action to prevent or delay diabetes.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 59:_ “I have not thought about it before 39.5% 48.9% 42.9% 45.1%”

### numeric-007 · numeric · medium

**Q:** What percentage of non-diabetic adults surveyed in 2016 stated that they had not previously thought about taking action to prevent or delay diabetes?

**A:** 45.1% of non-diabetic adults surveyed in 2016 stated that they had not previously thought about taking action to prevent or delay diabetes.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 59:_ “Non-PWD most commonly report not thinking about taking action to prevent/delay diabetes”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 59:_ “I have not thought about it before 39.5% 48.9% 42.9% 45.1%”

### numeric-008 · numeric · easy

**Q:** What percentage of adults with diabetes reported having more than one A1C test in the year prior to the 2016 National Diabetes Survey?

**A:** 73% of adults with diabetes reported having more than one A1C test in the year prior to the 2016 National Diabetes Survey.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 27:_ “2016: None 8%, Only one 19%, and More than one 73%.”

### numeric-009 · numeric · medium

**Q:** How many distinct healthcare providers and organizations are listed as options for who might have offered or provided an exercise program in the 2016 National Diabetes Survey?

**A:** There are 7 distinct healthcare providers and organizations listed as options for who might have offered or provided an exercise program in the 2016 National Diabetes Survey.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 86:_ “Q79 Which of the following offered or provided the program(s) for exercise?”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 86:_ “1. Doctor 2. Nurse practitioner 3. Physician's assistant (PA) 4. Nurse 5. Diabetes educator 6. Registered dietitian (RD) 7. Pharmacist”

### numeric-010 · numeric · medium

**Q:** How many distinct providers and organizations are listed as options for offering diabetes education classes in the 2016 National Diabetes Survey?

**A:** There are 14 distinct options listed for entities that may have offered or provided diabetes education programs.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 87:_ “1. Doctor 2. Nurse practitioner 3. Physician's assistant (PA) 4. Nurse 5. Diabetes educator 6. Registered dietitian (RD) 7. Pharmacist 8. Hospital 9. Health care insurance plan 10. Diabetes organization 11. Employer 12. The local community 13. Private business 14. Other”

### numeric-011 · numeric · easy

**Q:** What percentage of people with diabetes reported feeling totally confident in their ability to manage hypoglycemia according to the 2016 National Diabetes Survey?

**A:** 39.5% of respondents reported feeling totally confident in managing hypoglycemia.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 57:_ “Hypoglycemia 6.4% 6.4% 26.6% 21.0% 39.5%”

### numeric-012 · numeric · easy

**Q:** What is the total number of categories of people listed as potential sources of advice on preventing diabetes-related health problems in the 2016 National Diabetes Survey?

**A:** There are 12 categories of people listed who could provide advice or counseling on preventing diabetes-caused health problems.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 76:_ “1. Doctor 2. Nurse practitioner 3. Nurse 4. Physician's assistant (PA) 5. Diabetes educator 6. Registered dietitian (RD) 7. Pharmacist 8. Family member(s) 9. Friend(s) 10. Employer 11. Online help representative 12. Someone else”

### numeric-013 · numeric · easy

**Q:** What is the specific number assigned to 'Physician's assistant (PA)' in the list of diabetes care providers?

**A:** The specific number assigned to 'Physician's assistant (PA)' is 4.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 65:_ “4. Physician's assistant (PA)”

### numeric-014 · numeric · easy

**Q:** In the 2016 National Diabetes Survey, what was the reported perceived risk percentage for PWP individuals?

**A:** The reported perceived risk percentage for PWP individuals in 2016 was 79 percent.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 34:_ “This increase was significant for PWP, at 61 percent (n=125) in 2011, 73 percent (n=240) in 2014, and 79 percent (n=285) in 2016.”

### numeric-018 · numeric · easy

**Q:** How many specific medical conditions are listed as options for the question about regularly taking medication in the National Diabetes Survey?

**A:** There are 12 specific medical conditions listed.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 92:_ “1. High cholesterol 2. High blood pressure/hypertension 3. A heart condition 4. Damaged or failing kidneys 5. A stroke 6. A heart attack 7. Dental or oral health issues 8. Eye health or vision issues 9. Nerve pain or nerve damage 10. Memory problems 11. Sleep apnea 12. Depression”

### numeric-020 · numeric · easy

**Q:** What is the minimum number of feet allowed for a respondent's height entry in the NNDS 2016 questionnaire?

**A:** The minimum number of feet allowed is 4.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 62:_ “__ Feet [Range 4-7]”

### multi_hop-001 · multi_hop · hard

**Q:** If a patient with an A1C of 6.3 percent engages in more than 150 minutes of aerobic and muscle-strengthening exercise per week, how does their expected A1C reduction compare to someone with the same activity level but an A1C of 6.8 percent?

**A:** The patient with an A1C of 6.3 percent is in the prediabetes range, while the patient with 6.8 percent has diabetes. The guidelines recommend that people who engage in both aerobic and muscle-strengthening exercise attain the greatest benefit, and those with diabetes who exercise more than 150 minutes per week achieve even greater reductions in A1C. Therefore, the patient with diabetes (6.8%) is expected to see a greater A1C reduction from this exercise regimen than the patient with prediabetes (6.3%).

- _Guiding-Principles, p. 33:_ “Adults with diabetes who exercise more than 150 minutes per week have even greater reductions in A1C”
- _Guiding-Principles, p. 11:_ “A1C 5.7 percent to 6.4 percent or Fasting plasma glucose (FPG) 100 to 125 mg/dL”

### multi_hop-002 · multi_hop · medium

**Q:** Among non-diabetes adults who attended prevention classes in the 2016 survey, how does the percentage receiving advice on exercise compare to the percentage receiving advice on nutrition, and which healthcare provider was most commonly the source of these classes?

**A:** In the 2016 survey, 78 percent of participants received advice related to nutrition, while 62 percent received advice on exercise. The most common provider of these classes or counseling sessions for non-diabetes adults was their doctor or another healthcare professional, reported by 65 percent of respondents.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 78:_ “Increase your physical activity or exercise”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 40:_ “Advice related to nutrition: 78 percent (n=68)”

### multi_hop-006 · multi_hop · medium

**Q:** How do the guidelines for statin therapy in adults contrast with the specific clinical resource cited for managing pregestational diabetes in women of childbearing age?

**A:** Statin therapy guidelines focus on dosage titration and shared decision-making regarding cardiovascular risk factors in adults, while the management of pregestational diabetes in women of childbearing age references ACOG Practice Bulletin #60 as a specific clinical guide.

- _Guiding-Principles, p. 59:_ “Carefully titrate statin therapy dosage according to individual responses”
- _Guiding-Principles, p. 79:_ “Practice Bulletin #60: Pregestational diabetes mellitus”

### multi_hop-007 · multi_hop · medium

**Q:** In the National Diabetes Survey 2016, what specific medical conditions listed in the section regarding health professional referrals are distinct from the lifestyle counseling topics inquired about regarding employer-provided advice?

**A:** The section on employer-provided advice focuses on lifestyle and management behaviors such as controlling weight, reducing calories, and increasing physical activity, whereas the section on referrals and prescriptions specifically inquires about diagnosed medical conditions like high cholesterol and high blood pressure.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 80:_ “Control your weight or lose weight”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 91:_ “1. High cholesterol 2. High blood pressure/hypertension”

### multi_hop-008 · multi_hop · hard

**Q:** How does the study's definition of obesity using WHO BMI cutoffs support the conclusion that obesity poses a neurological risk beyond just cardiovascular and diabetic comorbidities?

**A:** By defining obesity via specific BMI thresholds, the study identifies a population at risk for the rapid epidemiological transition where obesity is linked to a three-fold increase in Alzheimer's disease risk, suggesting a neurological dimension to the condition.

- _obesity, p. 3:_ “proportions of obese (BMI ≥ 25) and not obese (BMI < 25)”
- _obesity, p. 7:_ “three-fold increase in the risk of developing AD among obese populations”

### multi_hop-009 · multi_hop · hard

**Q:** According to the guiding principles, how does the recommendation for first-line anti-hypertensive therapy in diabetes patients relate to the dietary advice given for glycemic control in those who do not use insulin?

**A:** The guidelines suggest that any anti-hypertensive class is appropriate for diabetes patients without clear indications for specific drugs, while separately advising that non-insulin users should monitor portion sizes using tools like the plate method for glycemic control, indicating a broad, individualized approach to management.

- _Guiding-Principles, p. 57:_ “any of these drug classes are appropriate first-line anti-hypertensive therapy”
- _Guiding-Principles, p. 32:_ “monitoring portion sizes may be more important and can be accomplished”

### multi_hop-010 · multi_hop · hard

**Q:** Contrast the demographic disparity observed in diabetes diagnosis rates among non-Hispanic Blacks with the specific types of management resources available to participants in the 2016 survey.

**A:** While non-Hispanic Blacks had the highest proportion of diagnosed diabetes at 25 percent, the survey instruments allowed participants to report attendance in specific self-management activities such as weight loss, exercise, nutrition, and diabetes education classes.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 16:_ “The highest proportion of PWD was among non-Hispanic Blacks, at 25 percent”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 85:_ “1. Weight loss 2. Exercise 3. Nutrition 4. Diabetes education classes”

### multi_hop-011 · multi_hop · medium

**Q:** How does the uncertainty regarding blood pressure targets for individuals with diabetes relate to the broader goal of enabling patients to manage their disease and risk factors for complications?

**A:** The uncertainty about whether lower blood pressure targets apply to people with diabetes complicates the clinical guidance, yet effective self-management education remains essential for patients to make informed decisions and assume responsibility for managing these specific risk factors for complications.

- _Guiding-Principles, p. 57:_ “whether lower targets are recommended for people with diabetes remains unsettled”
- _Guiding-Principles, p. 27:_ “essential to enable people with diabetes to make informed decisions”

### multi_hop-012 · multi_hop · medium

**Q:** Compare the specific health and wellness topics for which providers were asked to indicate offering classes or counseling sessions in the survey.

**A:** The survey asked respondents if providers offered sessions for general health and wellness as well as stress management, while also specifically inquiring about the availability of resources for smoking cessation.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 72:_ “classes, programs, coaching or counseling sessions for health and wellness”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 73:_ “classes, programs, coaching or counseling sessions for smoking cessation”

### multi_hop-014 · multi_hop · medium

**Q:** In the 2016 National Diabetes Survey, how did the proportion of people with diabetes who reported frequent A1C testing compare to the survey's inquiry regarding the use of social media platforms for learning about the disease?

**A:** While 73 percent of respondents who were aware of their testing frequency reported having their A1C levels checked more than once in the prior year, the survey also specifically asked participants if they used social media to learn about diabetes, with options ranging from often to once in a while.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 75:_ “Do you use social media (e.g., Facebook, Twitter) to help you learn about diabetes?”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 26:_ “percentage of PWD who had their A1C levels checked more than once”

### multi_hop-015 · multi_hop · medium

**Q:** What specific clinical assessment related to sensory function is recommended for patients, and what lifestyle intervention is designated as the cornerstone of treatment for those with prediabetes?

**A:** Health care teams should consider assessing for hearing loss and refer for further evaluation as needed. For individuals with prediabetes, lifestyle intervention involving regular physical activity and dietary changes leading to sustained weight loss is the cornerstone of treatment.

- _Guiding-Principles, p. 22:_ “Consider assessing for hearing loss and refer for further evaluation as needed”
- _Guiding-Principles, p. 16:_ “Lifestyle intervention that includes regular physical activity and dietary changes”

### multi_hop-016 · multi_hop · hard

**Q:** How does the long-term use of metformin support the clinical recommendation to evaluate specific vitamin deficiencies in patients with peripheral neuropathy?

**A:** Long-term metformin use increases the risk of deficient vitamin B12 levels, which can cause peripheral neuropathy, thereby supporting the guideline to assess peripheral neuropathy patients for B12 and other vitamin deficiencies.

- _Guiding-Principles, p. 2:_ “prevent or delay the onset of type 2 diabetes”
- _Guiding-Principles, p. 69:_ “long-term use of metformin increased the risk of low or frankly deficient vitamin B12 levels”

### multi_hop-017 · multi_hop · medium

**Q:** What percentage of people with diabetes received A1C testing more than once in the previous year, and how does this compare to the proportion of the general population that reported taking action on their diabetes risk?

**A:** 73 percent of aware respondents with diabetes had their A1C levels checked more than once by a professional in the prior year, which is higher than the 43 percent of the 'All Others' group who reported taking action on their diabetes risk.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 38:_ “PAR or All Others, at 71 percent (n=308), 52 percent (n=568), and 43 percent (n=272)”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 26:_ “percentage of PWD who had their A1C levels checked more than once by a doctor or other health care professional in the prior year was 73 percent”

### multi_hop-018 · multi_hop · medium

**Q:** If a patient on a weight-loss medication shows less than 5 percent weight loss after three months, what is the recommended clinical action, and how does the mortality benefit of empagliflozin compare to this timeframe?

**A:** The medication should be considered for discontinuation if weight loss is less than 5 percent in 3 months. In contrast, the mortality reduction observed with empagliflozin emerged within the first 6 months of the trial.

- _Guiding-Principles, p. 42:_ “If the medication is ineffective (less than 5 percent weight loss in 3 months)”
- _Guiding-Principles, p. 61:_ “the reduction in mortality emerged within the first 6 months of the trial”

### multi_hop-019 · multi_hop · hard

**Q:** How does the long-term effect of metformin in the DPP study on diabetes onset delay compare to the symptomatic improvements seen when treating patients with poorly controlled type 2 diabetes to an A1C of 7.5 percent?

**A:** In the DPP study, metformin delayed the onset of new diabetes by 2 years, whereas treating adults with type 2 diabetes to an A1C of 7.5 percent was shown to improve their quality of life and work productivity.

- _Guiding-Principles, p. 16:_ “Metformin reduced the rate of new diabetes by 18 percent at both 10 and 15 years, and delayed diabetes onset by 2 years.”
- _Guiding-Principles, p. 47:_ “Treatment of adults with type 2 diabetes with poor glucose control to lower A1C to a mean of 7.5 percent has been shown to improve quality of life and work productivity.”

### multi_hop-020 · multi_hop · hard

**Q:** What are the specific medication and referral requirements for a patient with an estimated GFR below 60 mL per minute per 1.73 m² who also has hypertension and albuminuria, given the general guidelines for A1C and renal management?

**A:** Such a patient should be managed with an ACE inhibitor or ARB for hypertension and albuminuria, while avoiding the combination of these two drug classes. Additionally, they should be screened for anemia, malnutrition, and mineral and bone disease due to their low GFR.

- _Guiding-Principles, p. 50:_ “Reassess A1C targets, patient preferences, and treatment strategies over time, and modify therapeutic goals as appropriate.”
- _Guiding-Principles, p. 67:_ “Screen for anemia, malnutrition (e.g., low serum albumin), and mineral and bone disease (potassium, bicarbonate, calcium, phosphorus, and vitamin D deficiency) when the estimated GFR is less than 60 mL per minute per 1.73 m 2.”

### multi_hop-021 · multi_hop · medium

**Q:** How does the level of awareness among people with diagnosed diabetes regarding the link between diabetes and cardiovascular disease compare to the specific types of counseling they were surveyed about receiving from their physician's assistants?

**A:** Eighty-three percent of people with diagnosed diabetes were aware that cardiovascular disease could be caused by diabetes, a significantly higher awareness than other groups, while the survey specifically evaluated whether they received advice from physician's assistants on weight control, diet, exercise, or medications.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 66:_ “From your physician's assistant (PA), did you receive advice or counseling to:”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 22:_ “Eighty-three percent of PWD reported awareness of the relationship between diabetes and CVD compared to 76 percent of PWP”

### multi_hop-022 · multi_hop · medium

**Q:** How did the sampling methodology of the nationwide survey relate to the specific stratification factors the study used to estimate pan-Indian obesity prevalence?

**A:** The survey used a multilevel stratified cluster sampling technique covering both urban and rural populations, which aligned with the study's purpose of stratifying obesity prevalence across urban/rural zones alongside nonmodifiable and modifiable factors like age, gender, education, and physical activity.

- _obesity, p. 1:_ “stratified across nonmodifiable (age and gender) and modifiable (education and physical activity levels) factors, and across zones and urban/rural”
- _obesity, p. 2:_ “multilevel stratified cluster sampling technique with random selection among urban and rural populations”

### multi_hop-023 · multi_hop · hard

**Q:** In the 2016 National Diabetes Survey, how did the specific question asking about being told of high diabetes risk relate to the subsequent findings regarding the proportion of adults receiving diabetes prevention counseling from doctors?

**A:** The survey included a specific question (Q7) asking if individuals had been told by a health professional they were at high risk for diabetes, and among those who had received counseling from doctors in the past 12 months, 82 percent reported doctors as the main source of their diabetes prevention advice.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 61:_ “Have you ever been told by a doctor or other health professional that you are at high risk for diabetes?”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 36:_ “The main sources of advice and counseling among non-PWD were doctors and family members, at 82 percent (n=348)”

### multi_hop-024 · multi_hop · medium

**Q:** Given that a significant portion of people not diagnosed with diabetes cited lack of support from friends or family as a reason for not planning to take action, what specific program implication did the NDEP list to address this barrier?

**A:** Because 12% of people with a weight problem and 5% of those at risk cited not having support from friends or family as a reason for not acting, the NDEP identified increasing support for family interventions as a potential program implication.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 41:_ “I do not have support from friends or family: PWP 12%, PAR 5%”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 9:_ “Increase support for family interventions”

### multi_hop-025 · multi_hop · hard

**Q:** How does the difference in obesity rates between inactive urban individuals with higher education and active rural individuals with lower education compare to the general odds ratio for obesity in urban versus rural populations?

**A:** The specific subgroup comparison shows a gap of approximately 32.7 percentage points (58.1% vs 25.38%), whereas the broader urban versus rural comparison indicates that urban populations have 1.3 times higher odds of being obese than rural counterparts.

- _obesity, p. 7:_ “obesity is at 58.1% among inactive urban dwellers”
- _obesity, p. 6:_ “urban populations have 1.3 times higher odds of being obese”

### multi_hop-026 · multi_hop · medium

**Q:** Which racial or ethnic group reported the highest frequency of seeing their usual healthcare provider at least every few months, and how does this specific demographic data support the National Diabetes Education Program's claim of providing usable evidence-based information?

**A:** Non-Hispanic Blacks reported the highest frequency at 64%. This specific demographic insight contributes to the evidence-based information that allows the NDEP and its partners to tailor prevention and management strategies effectively.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 28:_ “64 percent (n=500) of non-Hispanic Blacks reporting”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 45:_ “usable, evidence-based information on the U.S. adult public's perspectives”

### multi_hop-027 · multi_hop · hard

**Q:** How does the patient-centered approach of asking individuals about their specific challenges relate to the findings from the lifestyle intervention arm regarding weight loss maintenance?

**A:** The patient-centered approach facilitates collaboration to address individual needs, which is relevant because the lifestyle intervention arm showed that participants achieved a mean 6 percent weight loss maintenance over 10 years, suggesting that tailored management supports long-term success.

- _Guiding-Principles, p. 78:_ “develop and implement an effective diabetes management plan”
- _Guiding-Principles, p. 39:_ “maintained a mean 6 percent weight loss over the”

### multi_hop-028 · multi_hop · medium

**Q:** How does the finding that Hispanic people with diabetes had a lower percentage of a specific metric compared to other groups align with the National Diabetes Education Program's objective to reduce health disparities?

**A:** The survey found that Hispanic people with diabetes had a lower percentage (82 percent) for the metric compared to non-Hispanic Black (92 percent) and White (89 percent) groups. This disparity aligns with the NDEP's goal to reduce health disparities in populations disproportionately burdened by diabetes.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 25:_ “percentage was lower among Hispanic PWD, at 82 percent”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 11:_ “Reduce health disparities in populations disproportionately burdened by diabetes.”

### factual-001 · factual · easy

**Q:** Which specialists should manage individuals with high-risk feet such as those with Charcot feet?

**A:** Individuals with high-risk feet, including those with Charcot feet, should be referred to a foot care specialist for management and ongoing surveillance.

- _Guiding-Principles, p. 71:_ “Refer people with high-risk feet, including those with history of foot ulcer or amputation, major deformities such as Charcot feet, or current foot ulcers, to a foot care specialist”

### factual-003 · factual · easy

**Q:** How many times higher are the odds of obesity in inactive individuals compared to those who engage in vigorous activity?

**A:** The odds of being obese are 3.8 times higher in inactive persons compared to those who perform vigorous activity.

- _obesity, p. 7:_ “the odds of being obese increases by a factor of 3.8 in inactive persons as compared to those who do vigorous activity”

### factual-005 · factual · easy

**Q:** Which organization published the 2013 guidelines for managing overweight and obesity in adults?

**A:** The 2013 guidelines for managing overweight and obesity in adults were published by The Obesity Society, American College of Cardiology, and American Heart Association.

- _Guiding-Principles, p. 65:_ “The Obesity Society, American College of Cardiology, American Heart Association. Guidelines (2013) for Managing Overweight and Obesity in Adults.”

### factual-006 · factual · medium

**Q:** Why is blood pressure control described as particularly imperative for individuals with diabetic nephropathy?

**A:** It is imperative to prevent the progression of nephropathy and because nephropathy is a risk factor for cardiovascular disease.

- _Guiding-Principles, p. 66:_ “it is particularly imperative in people with diabetic nephropathy, to prevent progression of nephropathy and because nephropathy is a risk factor for cardiovascular disease (CVD).”

### factual-007 · factual · easy

**Q:** Which medical society was represented by Farhad Zangeneh on the core writing and review team?

**A:** Farhad Zangeneh represented the American Association of Clinical Endocrinologists.

- _Guiding-Principles, p. 3:_ “Farhad Zangeneh, M.D., FACP, FACE, American Association of Clinical Endocrinologists”

### factual-009 · factual · easy

**Q:** What specific time frame does the survey question regarding the consideration of bariatric surgery cover?

**A:** The survey question asks about the past 6 months.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 82:_ “In the past 6 months, have you considered having bariatric surgery”

### factual-010 · factual · easy

**Q:** What specific aspect of diet is one of the recommendations for which participants were asked if they received advice from their employer?

**A:** Participants were asked if they received advice from their employer to reduce calories and/or portion sizes in their diet.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 68:_ “Reduce calories and/or portion sizes in your diet”

### factual-011 · factual · medium

**Q:** According to the TODAY trial findings, what specific factor was a strong predictor for the durability of sustained glycemic control after initial metformin use?

**A:** The degree of A1C-lowering after initial metformin use was a strong predictor of the durability of sustained glycemic control.

- _Guiding-Principles, p. 75:_ “The degree of A1C-lowering after initial metformin use was a strong predictor of the durability of sustained glycemic control.”

### factual-013 · factual · medium

**Q:** What was the overall percentage point increase in the proportion of people with prediabetes between 2011 and 2016?

**A:** The overall proportion of people with prediabetes increased by 6 percentage points from 2011 to 2016.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 15:_ “A significant 6 percentage point increase was found among the proportion of PWP overall from 2011 to 2016.”

### factual-014 · factual · easy

**Q:** What percentage of people with diabetes in the 2016 NNDS reported receiving advice from their doctor?

**A:** 94 percent of people with diabetes who received advice about diabetes in the past year reported receiving it from their doctor.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 42:_ “94 percent reported receiving advice or counseling from their doctor”

### factual-015 · factual · easy

**Q:** In the NNDS 2016 survey, what is the highest level of distress indicated on the 5-point scale for diabetes-related questions?

**A:** The highest level of distress on the scale is 5, which is labeled as serious distress.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 83:_ “where 1 is no distress and 5 is serious distress”

### factual-016 · factual · easy

**Q:** How do point-of-care A1C tests compare to clinical laboratory results in terms of accuracy?

**A:** Point-of-care A1C tests are less accurate than clinical laboratory results.

- _Guiding-Principles, p. 51:_ “they are less accurate than clinical laboratory results”

### factual-024 · factual · easy

**Q:** How much higher are the odds of being obese for urban populations compared to rural populations?

**A:** Urban populations have 1.3 times higher odds of being obese compared to their rural counterparts.

- _obesity, p. 6:_ “urban populations have 1.3 times higher odds of being obese compared to their rural counterparts”

### factual-025 · factual · easy

**Q:** Which four entities were specifically listed as potential providers of exercise classes or programs in the 2016 National Diabetes Survey?

**A:** The four entities listed were a doctor or other health professional, a health care insurance plan, an employer, and the local community.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 71:_ “1. My doctor or other health professional”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 71:_ “2. My health care insurance plan 3. My employer 4. The local community”

### factual-026 · factual · medium

**Q:** What specific clinical approach is recommended for individuals over 75 years old with multiple cardiovascular risk factors when considering statin therapy?

**A:** Clinicians should consider using statins in the context of shared decision-making, acknowledging the lack of strong evidence for this age group.

- _Guiding-Principles, p. 59:_ “Consider use of statins for primary prevention in those under age 40 years or over age 75 years”
- _Guiding-Principles, p. 59:_ “in the context of shared decision-making regarding the lack of strong evidence”

### factual-027 · factual · easy

**Q:** What amount of weight loss must a Medicare beneficiary achieve within the first six months to maintain coverage for intensive behavioral therapy?

**A:** The beneficiary must achieve a weight loss of at least 3 kg within the first 6 months.

- _Guiding-Principles, p. 41:_ “if the person achieves a weight loss of at least 3 kg within the first 6 months.”

### factual-028 · factual · easy

**Q:** What percentage of participants with diabetes used paper calendars, diaries, or journals for tracking activities in the 2016 National Diabetes Survey?

**A:** 36 percent of participants with diabetes used paper calendars, diaries, or journals to track diabetes-related activities.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 33:_ “Paper calendars, diaries, or journals to track diabetes-related activities were used by 36 percent (n=187) of PWD.”

### factual-030 · factual · easy

**Q:** What specific treatments are used to reduce the risk of vision loss in people with high-risk proliferative retinopathy or clinically significant macular edema?

**A:** Laser photocoagulation therapy is used to reduce the risk of vision loss in these patients.

- _Guiding-Principles, p. 68:_ “laser photocoagulation therapy has been known for many years to reduce the risk of vision loss.”

### factual-032 · factual · easy

**Q:** In the employer counseling section of the National Diabetes Survey 2016, which specific action regarding diet is asked about as item number 2?

**A:** The specific action asked about is reducing calories and/or portion sizes in the patient's diet.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 80:_ “2. Reduce calories and/or portion sizes in your diet”

### factual-033 · factual · easy

**Q:** In which academic journal was the 2014 study by Brunisholz et al. on diabetes self-management education published?

**A:** The study was published in the Journal of Multidisciplinary Healthcare.

- _Guiding-Principles, p. 29:_ “Journal of Multidisciplinary Healthcare. 2014;7:533-542.”

### factual-034 · factual · easy

**Q:** What specific dietary adjustment is listed as a method to reduce the risk of developing diabetes in the National Diabetes Survey 2016?

**A:** The survey lists reducing calories and/or portion sizes in the diet as a method to reduce the chance of getting diabetes.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 69:_ “Reduce calories and/or portion sizes in your diet”

### factual-038 · factual · easy

**Q:** Which professional organization issued the final recommendation statement regarding screening for gestational diabetes mellitus?

**A:** The USPSTF issued the final recommendation statement on screening for gestational diabetes mellitus.

- _Guiding-Principles, p. 14:_ “USPSTF Final Recommendation Statement. Gestational Diabetes Mellitus, Screening”

### factual-039 · factual · easy

**Q:** In which academic journal was the 2014 study by Brunisholz and colleagues published?

**A:** The study was published in the Journal of Multidisciplinary Healthcare.

- _Guiding-Principles, p. 29:_ “Journal of Multidisciplinary Healthcare. 2014;7:533-542.”

### factual-040 · factual · easy

**Q:** How many adult participants were included in the data analysis for the study estimating the pan-Indian prevalence of obesity?

**A:** The analysis included data from 1,00,531 adults.

- _obesity, p. 1:_ “Data for 1,00,531 adults from a nationwide randomized cluster sample survey”

### factual-041 · factual · easy

**Q:** Which specific year is associated with the VA/DoD Clinical Practice Guideline for managing Type 2 Diabetes Mellition in Primary Care listed in the document?

**A:** The guideline is associated with the year 2017.

- _Guiding-Principles, p. 65:_ “Management of Type 2 Diabetes Mellitus in Primary Care - 2017”

### factual-042 · factual · easy

**Q:** What percentage of respondents in the 2014 and 2016 NNDS indicated that a diabetes educator provided their counseling or advice?

**A:** 21% of respondents indicated that a diabetes educator provided their counseling or advice.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 37:_ “Diabetes educat or 21%”

### factual-045 · factual · easy

**Q:** What were the specific conditions that 2016 survey respondents were most likely to select as being caused by diabetes?

**A:** Respondents were most likely to select Amputation, Foot ulcers, Blindness, and Death.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 21:_ “respondents were most likely to select "Amputation," "Foot ulcers," "Blindness," and "Death."”

### factual-046 · factual · easy

**Q:** In the 2016 National Diabetes Survey, what was the specific percentage of PWP respondents who reported taking actions to prevent diabetes?

**A:** 71 percent of PWP respondents reported taking some action to prevent diabetes in the past year.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 44:_ “This rate was significantly higher for PWP, at 71 percent.”

### factual-050 · factual · easy

**Q:** What is the primary focus of Principle 6 in the guiding principles for diabetes care?

**A:** Principle 6 focuses on addressing overweight and obesity as part of diabetes management.

- _Guiding-Principles, p. 4:_ “Principle 6: Address Overweight and Obesity in the Management of Diabetes”

### factual-052 · factual · easy

**Q:** According to the National Diabetes Survey NNDS 2016, what specific action must a respondent take if they answer 'No' to the question about attending diabetes management programs in the past year?

**A:** The respondent must skip to question 84.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 85:_ “2. No [SKIP TO Q. 84]”

### factual-053 · factual · easy

**Q:** What is the recommended screening frequency for women with a history of gestational diabetes who had a normal postpartum test?

**A:** They should be screened at least once every 3 years.

- _Guiding-Principles, p. 9:_ “at least once every 3 years if the postpartum test was normal”

### factual-054 · factual · medium

**Q:** Why are ACE inhibitors and ARBs considered contraindicated for women of child-bearing potential according to the provided guidelines?

**A:** They are contraindicated in pregnancy, and a high proportion of pregnancies are unplanned.

- _Guiding-Principles, p. 58:_ “ACE inhibitors and ARBs are contraindicated in pregnancy”
- _Guiding-Principles, p. 58:_ “a high proportion of pregnancies are unplanned”

### factual-055 · factual · easy

**Q:** According to recent evidence, how does the risk of developing Alzheimer's disease change for individuals with obesity but without type 2 diabetes?

**A:** Individuals with obesity but without type 2 diabetes have a three-fold increased risk of developing Alzheimer's disease.

- _obesity, p. 2:_ “New evidence is emerging which indicates that obesity without type 2 diabetes results in a three-fold increase in the risk of developing Alzheimer's disease (AD).”

### factual-056 · factual · easy

**Q:** What is the obesity rate among urban adults who have a university-level education?

**A:** The obesity rate among urban adults with university-level education is 46.65%.

- _obesity, p. 7:_ “the education penalty is more pronounced in the urban population (46.65% of urban adults with university-level education are obese)”

### factual-057 · factual · medium

**Q:** What is the proposed neurological mechanism behind impaired appetite regulation in obese individuals?

**A:** The proposed mechanism is cerebral insulin resistance, which leads to increased hepatic glucose production and reduced muscle glucose intake.

- _obesity, p. 2:_ “an impaired appetite regulation in obese individuals is because of cerebral insulin resistance, leading to both an increased hepatic glucose production and a reduced muscle glucose intake”

### factual-058 · factual · easy

**Q:** What are the specific topics of advice or counseling listed in question Q58 of the 2016 National Diabetes Survey regarding a diabetes educator?

**A:** The topics include controlling or losing weight, reducing calories and portion sizes, following a diabetes meal plan, increasing physical activity or exercise, visiting the doctor regularly, and taking medicine.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 78:_ “Control your weight or lose weight 2. Reduce calories and/or portion sizes in your diet”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 78:_ “Increase your physical activity or exercise 5. Visit your doctor regularly 6. Take your medicine”

### factual-059 · factual · easy

**Q:** Which specific health professionals are mentioned in the 2016 National Diabetes Survey questions regarding the receipt of advice or counseling?

**A:** The survey questions mention receiving advice or counseling from a pharmacist, as indicated in question Q60.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 79:_ “From your pharmacist, did you receive advice or counseling to:”

### factual-060 · factual · easy

**Q:** What are the possible responses for question Q51 regarding how often a doctor or other health professional checked an individual's A1C level in the past 12 months?

**A:** The possible responses are more than once, only once, not at all, and don't know.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 76:_ “More than once 2. Only once 3. Not at all 4. Don't know”

### factual-061 · factual · medium

**Q:** What are the specific contraindications for bariatric surgery mentioned in the clinical guidelines?

**A:** Contraindications include comorbidities that severely limit life expectancy or increase surgical risk, active drug or alcohol abuse, uncontrolled psychiatric illness, lack of understanding of the procedure's risks and benefits, and unwillingness to commit to long-term follow-up.

- _Guiding-Principles, p. 43:_ “Contraindications to bariatric surgery include comorbidities that severely limit life expectancy or that greatly increase risk of the bariatric surgery procedure, active drug or alcohol abuse, uncontrolled psychiatric illness, lack of understanding of the expected risks and benefits of the procedure, and unwillingness to commit to the required long-term follow-up.”
- _Guiding-Principles, p. 43:_ “lack of understanding of the expected risks and benefits of the procedure”

### factual-063 · factual · hard

**Q:** Which specific group of respondents was found to be significantly less likely than others to plan walking and increasing physical activity at work or home?

**A:** People with prediabetes (PWP), but not people with type 2 diabetes (PAR), were significantly less likely to report planning to walk and to build more physical activity into their daily work or at home.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 39:_ “PWP (but not PAR) were significantly less likely than All Others to report planning to walk and to build more physical activity into their daily work or at home.”

### factual-064 · factual · medium

**Q:** In the National Diabetes Survey 2016, what are the specific types of assistance that others may have provided to help participants manage their diabetes over the last year?

**A:** The specific types of assistance include helping to eat better or healthier, exercising with the participant, giving rides to classes or programs, helping with medicines, offering encouragement, helping manage stress, and taking care of children so the participant could participate in activities.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 88:_ “Help you to eat better or healthier?”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 88:_ “Take care of your children so you could participate in classes, programs, or exercise?”

### factual-066 · factual · easy

**Q:** How did the sample size for the National Diabetes Survey change between the 2006 round and the 2016 round?

**A:** The sample size increased from 1,763 in the 2006 round to 2,517 in the 2016 round.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 13:_ “2006: March through June Adults 45 years of age and older 1,763”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 13:_ “2016: August Adults 35 years of age and older 2,517”

### factual-067 · factual · easy

**Q:** What is the maximum value on the scale used to measure confidence in performing specific diabetes-related activities in the 2016 National Diabetes Survey?

**A:** The maximum value on the scale is 5, which corresponds to being totally confident.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 83:_ “on a scale of 1 to 5, where 1 is not at all confident and 5 is totally confident”

### factual-068 · factual · easy

**Q:** Which response option is provided for individuals who do not wish to disclose whether they have been identified by a healthcare provider as having a high risk of developing diabetes?

**A:** The option provided is "Prefer not to answer".

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 61:_ “Prefer not to answer”

### factual-071 · factual · medium

**Q:** What action is recommended when there is a significant difference between measured A1C and glucose levels?

**A:** Clinicians should consider that the A1C assay may not be reliable for that specific individual.

- _Guiding-Principles, p. 10:_ “Marked discrepancies between measured A1C and glucose levels should prompt consideration that the A1C assay may not be reliable for that individual”

### factual-072 · factual · easy

**Q:** Which organization conducted the national probability-based online survey for the 2016 National Diabetes Survey?

**A:** GfK, a private research organization specializing in probability-based sampling, conducted the survey.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 8:_ “GfK, a private research organization specializing in probability-based sampling, conducted a national probability-based online survey”

### factual-073 · factual · easy

**Q:** Which survey question number asks respondents to identify who has encouraged them to attend diabetes management programs?

**A:** Question 74 is the survey item that asks respondents to specify who encouraged their attendance at diabetes management programs.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 84:_ “Q74 In the past 12 months, who has encouraged you to attend programs, self-help groups, or classes to help you manage your diabetes?”

### factual-076 · factual · easy

**Q:** According to the guidelines on aerobic physical activities, what speed threshold distinguishes bicycling as a vigorous intensity exercise from a moderate one?

**A:** Bicycling is considered vigorous intensity when performed at 10 miles per hour or faster, whereas bicycling slower than 10 miles per hour is classified as moderate intensity.

- _Guiding-Principles, p. 34:_ “Bicycling slower than 10 miles per hour”
- _Guiding-Principles, p. 34:_ “Bicycling 10 miles per hour or faster”

### factual-077 · factual · medium

**Q:** How can food insecurity in the United States negatively affect the self-management of diabetes for affected patients?

**A:** Food insecurity may impair diabetes self-management and increase the risk for hypoglycemia. It can also increase chronic physiologic stress due to the challenge of living with limited resources.

- _Guiding-Principles, p. 21:_ “Food insecurity is common in the United States and may impair diabetes self-management and increase the risk for hypoglycemia.”
- _Guiding-Principles, p. 21:_ “The challenge of living with limited resources may also increase chronic physiologic stress.”

### factual-078 · factual · easy

**Q:** In the study regarding obesity in India, which two factors were identified as the strongest determinants of the condition?

**A:** Physical activity and aging were identified as the strongest determinants of obesity in the study.

- _obesity, p. 1:_ “Physical activity and aging are the strongest determinants of obesity.”

### paraphrased-001 · paraphrased · medium

**Q:** What specific statistical method was used to determine the likelihood of having excess body weight based on factors like age and gender?

**A:** A binary logistic regression analysis was used to calculate the odds ratios for examining the association between various factors (age, gender, education level, physical activity level, and urban/rural) and the outcome of obesity.

- _obesity, p. 3:_ “Odds ratios (OR) were calculated from a binary logistic regression analysis to examine the association between various factors (age, gender, education level, physical activity level, and urban/rural) and the outcome (obesity).”

### paraphrased-002 · paraphrased · easy

**Q:** How many people were included in the total count after the survey data was adjusted to match the target population?

**A:** The total sample size of eligible respondents was 2,517 after the weights were scaled.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 48:_ “scaled the weights to sum to the sample size of total respondents (n=2517)”

### paraphrased-003 · paraphrased · medium

**Q:** Besides controlling weight, what other three actions did pharmacists advise diabetic patients to take?

**A:** Pharmacists advised patients to reduce calories or portion sizes in their diet, increase their physical activity or exercise, and take medicines.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 67:_ “1. Control your weight or lose weight 2. Reduce calories and/or portion sizes in your diet 3. Increase your physical activity or exercise 4. Take medicines”

### paraphrased-004 · paraphrased · medium

**Q:** What kinds of support could family members or friends provide to help someone handle their diabetes over the last year?

**A:** They could assist with eating healthier foods, exercising together, providing transportation to health programs, helping take medication, offering emotional support, helping manage stress, or watching the person's children so they can attend classes or exercise.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 88:_ “Help you to eat better or healthier?”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 88:_ “Take care of your children so you could participate in classes, programs, or exercise?”

### paraphrased-005 · paraphrased · easy

**Q:** What was the main reason given by people who said they were not likely to start working out or slim down in the coming half-year?

**A:** The primary reason was that they had never previously considered doing so. A smaller group said they didn't know what other options were available, and some said other matters were more urgent to them at the time.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 40:_ “I have not thought about it before": 45 percent (n=276)”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 40:_ “I do not know what else to do": 28 percent (n=182)”

### paraphrased-006 · paraphrased · hard

**Q:** According to the study on weight issues in India, which factor had the biggest impact on the likelihood of becoming overweight, and who is most at risk?

**A:** Lack of movement and physical exercise was the most significant factor increasing the chances of being overweight, even more than age. The group at highest risk consists of older, college-educated city residents who do not exercise regularly.

- _obesity, p. 1:_ “The odds ratio for physical activity was 3.83, stronger than age (1.58)”
- _obesity, p. 1:_ “Obesity is the highest among aging urban men and women who are college educated and are sedentary.”

### paraphrased-007 · paraphrased · easy

**Q:** What are the four specific health habits or actions that a doctor's assistant might advise a patient to change or start?

**A:** The four specific actions are to control or lose weight, eat fewer calories or smaller meals, increase exercise, and take medication.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 66:_ “Control your weight or lose weight”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 66:_ “Increase your physical activity or exercise”

### paraphrased-008 · paraphrased · medium

**Q:** What percentage of adults with the condition received guidance on how to manage it in the year prior to the 2016 survey?

**A:** 62 percent of people with diabetes received advice or counseling for diabetes management in the past 12 months of the 2016 survey.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 29:_ “receiving advice or counseling for diabetes management in the past 12 months was common among PWD, at 62 percent (n=325)”

### paraphrased-009 · paraphrased · medium

**Q:** According to the guidelines, what is the specific goal of the second principle regarding the early stage before full-blown diabetes?

**A:** The goal of the second principle is to manage prediabetes to prevent or delay the onset of Type 2 Diabetes.

- _Guiding-Principles, p. 4:_ “Principle 2: Manage Prediabetes to Prevent or Delay the Onset of Type 2 Diabetes”

### paraphrased-010 · paraphrased · medium

**Q:** What is the main aim of the National Diabetes Education Program regarding the spread of diabetes and its early stages?

**A:** The main aim of the National Diabetes Education Program is to lower the overall impact of diabetes and prediabetes by helping people adopt proven methods to stop or slow down the start of the disease and its related health issues.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 11:_ “The overall goal of the NDEP is to reduce the burden of diabetes and prediabetes”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 11:_ “by facilitating the adoption of proven approaches to prevent or delay the onset of diabetes”

### paraphrased-012 · paraphrased · easy

**Q:** What specific daily medication is recommended for diabetic adults who have already had heart or artery disease?

**A:** Adults with diabetes and a history of atherosclerotic cardiovascular disease should take low-dose aspirin, such as 81 mg daily.

- _Guiding-Principles, p. 60:_ “Use low-dose aspirin (e.g., 81 mg daily) in adults with diabetes and a history of atherosclerotic CVD.”

### paraphrased-013 · paraphrased · easy

**Q:** According to the survey, what kinds of health tips could a person get from their relatives?

**A:** Relatives might give advice on how to manage one's body weight, eat fewer calories or smaller meals, get more exercise, or take specific medications.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 68:_ “Control your weight or lose weight”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 68:_ “Increase your physical activity or exercise”

### paraphrased-015 · paraphrased · medium

**Q:** Did the number of people in the 2016 survey who thought diabetes could lead to heart or brain issues go up compared to the previous year?

**A:** Yes, the percentage of people who felt a heart problem or stroke could be caused by diabetes rose from 73% in 2014 to 75% in 2016, though this change was not considered statistically large.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 22:_ “The proportion of respondents selecting a CVD outcome increased from 2014 (73%) to 75 percent in 2016”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 22:_ “this increase was not significant”

### paraphrased-016 · paraphrased · medium

**Q:** Which three racial or ethnic categories were used to adjust the survey data so that it matches the demographics of Americans over 35?

**A:** The data was adjusted using three groups: White, Other, and Multi-Races/Non-Hispanic; African American/Non-Hispanic; and Hispanic.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 48:_ “1=White, Other, Multi-Races/NonHispanic; 2=African American/Non-Hispanic; 3=Hispanic”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 48:_ “weighted all respondents from the combined three race groups”

### paraphrased-017 · paraphrased · easy

**Q:** By roughly how much does specialized diabetes self-management training lower a patient's average blood sugar metric compared to standard care?

**A:** Engagement in this type of support significantly decreases A1C by an average of 0.6 percent compared to usual care.

- _Guiding-Principles, p. 27:_ “Engagement in DSMES has been shown to significantly decrease A1C by an average of 0.6 percent compared to usual care”

### paraphrased-018 · paraphrased · medium

**Q:** What specific foot conditions require a patient to be sent to a specialist for continued monitoring and treatment?

**A:** Patients should be referred if they have high-risk feet, which includes a history of foot ulcers or amputation, major deformities like Charcot feet, or current foot ulcers.

- _Guiding-Principles, p. 71:_ “Refer people with high-risk feet, including those with history of foot ulcer or amputation, major deformities such as Charcot feet, or current foot ulcers”
- _Guiding-Principles, p. 71:_ “to a foot care specialist for management and ongoing surveillance”

### paraphrased-019 · paraphrased · easy

**Q:** What are three specific health conditions that can be linked to being overweight, making it a serious public health issue?

**A:** Being overweight is linked to type 2 diabetes, heart problems, and Alzheimer's disease.

- _obesity, p. 1:_ “Given the high cost of obesity in terms of type 2 diabetes, cardiovascular diseases, and Alzheimer's disease”
- _obesity, p. 1:_ “urgent public health measures are necessary to reduce its impact”

### paraphrased-020 · paraphrased · medium

**Q:** For someone just diagnosed with the most common form of adult diabetes, what is the usual first line of treatment, assuming they don't have any medical reasons to avoid it?

**A:** The usual first line of treatment is taking metformin along with making changes to their lifestyle.

- _Guiding-Principles, p. 50:_ “metformin, together with lifestyle modification, is the preferred initial therapy at time of diagnosis”
- _Guiding-Principles, p. 50:_ “unless metformin is contraindicated”

### paraphrased-021 · paraphrased · hard

**Q:** At what weight measurement might a doctor suggest weight loss surgery for a person who is not of Asian descent, if their blood sugar levels are not well controlled by medication alone?

**A:** A doctor might suggest weight loss surgery for a person who is not of Asian descent when their body mass index (BMI) is as low as 30 kg/m2.

- _Guiding-Principles, p. 43:_ “considering surgery in those with BMI as low as 30 kg/m2”
- _Guiding-Principles, p. 43:_ “if glycemic control is inadequate despite optimal medical therapy”

### paraphrased-022 · paraphrased · easy

**Q:** Which racial or ethnic groups were found to have noticeably higher rates of the condition compared to white individuals?

**A:** Non-Hispanic Black and Hispanic individuals were found to have significantly higher rates of the condition compared to non-Hispanic White individuals.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 8:_ “rates of diabetes significantly higher among both non-Hispanic Blacks and Hispanics when compared to non-Hispanic Whites.”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 8:_ “Race/ethnicity was significantly related to a diagnosis of diabetes”

### paraphrased-024 · paraphrased · medium

**Q:** How much greater is the likelihood of having heart problems for adults with the condition compared to those without it?

**A:** Adults with the condition have an age-standardized risk ratio of 1.9 to 2.5 for overall heart disease compared to adults without the condition, meaning they are 1.9 to 2.5 times more likely to have it.

- _Guiding-Principles, p. 56:_ “The prevalence of overall heart disease is higher among adults with diabetes than adults without diabetes with an age-standardized risk ratio varying from 1.9 to 2.5.”
- _Guiding-Principles, p. 56:_ “Cardiovascular disease (CVD) is the leading cause of death for people with diabetes”

### paraphrased-026 · paraphrased · medium

**Q:** Which healthcare professional is asked in the survey about giving tips on diet and exercise?

**A:** The survey specifically asks if the patient received advice from their nurse practitioner regarding weight control, diet, and exercise.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 77:_ “From your nurse practitioner, did you receive advice or counseling to:”

### paraphrased-028 · paraphrased · easy

**Q:** How common is it for someone to have a parent or sibling who also has juvenile diabetes?

**A:** Only about 10 percent of people with type 1 diabetes have a family history of the condition.

- _Guiding-Principles, p. 9:_ “only 10 percent of people with type 1 diabetes have a family history of the disease.”

### paraphrased-029 · paraphrased · medium

**Q:** For elderly patients with diabetes who are in good health, what is the suggested target for their A1C levels?

**A:** For older adults who are healthy with few coexisting chronic illnesses and intact cognitive and functional status, they might be treated to similar goals as younger adults.

- _Guiding-Principles, p. 77:_ “Those who are healthy (few coexisting chronic illnesses, intact cognitive and functional status) might be treated to similar goals as younger adults.”

### follow_up-001 · follow_up · medium

> _user:_ What are the sources listed that might offer exercise classes or counseling?
> _assistant:_ The sources listed include a doctor or other health professional, a health care insurance plan, an employer, the local community, and private business.

**Q:** What specific types of services were these sources asked to provide?

**A:** These sources were asked to provide classes, programs, coaching, or counseling sessions for exercise.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 71:_ “offer or provide the classes, programs, coaching or counseling sessions for exercise”

### follow_up-002 · follow_up · medium

> _user:_ How did the percentage of non-PWD receiving advice from diabetes educators change between 2014 and 2016?
> _assistant:_ The proportion of non-PWD receiving diabetes prevention advice and counseling from diabetes educators increased significantly from 13 percent in 2014 to 21 percent in 2016.

**Q:** What other significant increase was reported for that same group?

**A:** There was also a significant increase in the proportion of non-PWD who reported that a diabetes educator encouraged them to attend programs or classes to prevent diabetes.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 43:_ “proportion of non-PWD who reported that a diabetes educator encouraged them to attend programs or classes to prevent diabetes increased significantly”

### follow_up-003 · follow_up · medium

> _user:_ What has been the trend in complications for people with diabetes due to improved risk factor control?
> _assistant:_ Rates of complications, particularly for cardiovascular disease, have declined among people with diabetes as a result of improved risk factor control.

**Q:** What is the current percentage of adults with diabetes who have an A1C greater than 8?

**A:** According to the analysis of national survey data, 22 percent of adults with diabetes have an A1C greater than 8.

- _Guiding-Principles, p. 5:_ “22 percent of adults with diabetes have A1C > 8”

### follow_up-004 · follow_up · medium

> _user:_ What are the health problems listed as options for respondents to identify as potentially caused by diabetes?
> _assistant:_ The listed health problems include stroke, heart attack, kidney disease, depression, and death.

**Q:** In the follow-up question asking for the three most serious problems, what specific condition involving the legs is listed as an option?

**A:** Amputation, loss of foot or leg is listed as one of the options for the most serious problems.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 63:_ “8. Amputation, loss of foot or leg”

### follow_up-005 · follow_up · medium

> _user:_ What types of classes or counseling sessions are listed for preventing or delaying diabetes in the past 12 months?
> _assistant:_ The types listed include weight loss, exercise, nutrition, health/wellness, stress management, and smoking cessation.

**Q:** If a participant did not attend any of those sessions, what instruction is given regarding the next question?

**A:** The participant is instructed to skip to question 43.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 70:_ “No [SKIP TO Q. 43]”

### follow_up-006 · follow_up · hard

> _user:_ Which classes of diabetes medications are associated with weight reduction?
> _assistant:_ Biguanides are the class of diabetes medications associated with weight reduction.

**Q:** What is the BMI threshold for nonpregnant adults to use the FDA-approved weight-loss medications mentioned?

**A:** The BMI threshold is 27 kg/m2 or higher.

- _Guiding-Principles, p. 41:_ “BMI ≥ 27 kg/m2”

### follow_up-007 · follow_up · medium

> _user:_ Which organizations collaborated with the NDEP to develop the new clinical principles?
> _assistant:_ The American Academy of Family Physicians, American Association of Clinical Endocrinologists, and American College of Physicians collaborated with the NDEP.

**Q:** What specific new principle was added to address an ongoing epidemic?

**A:** A new principle titled "Address Overweight and Obesity in the Management of Diabetes" was added.

- _Guiding-Principles, p. 6:_ “development of a new Principle in this updated document, "Address Overweight and Obesity in the Management of Diabetes."”

### follow_up-008 · follow_up · medium

> _user:_ What is the minimum duration for aerobic activity episodes?
> _assistant:_ Aerobic activity should be performed in episodes of at least 10 minutes.

**Q:** If someone is participating in that type of activity at a vigorous intensity, what are some examples of exercises?

**A:** Examples of vigorous-intensity aerobic activities include race-walking, jogging, running, swimming laps, tennis (singles), aerobic dancing, and heavy gardening.

- _Guiding-Principles, p. 34:_ “Vigorous intensity • Race-walking, jogging, or running • Swimming laps • Tennis (singles) • Aerobic dancing”

### follow_up-009 · follow_up · medium

> _user:_ What specific data points were required for individuals to be included in the study?
> _assistant:_ Inclusion required data on height, weight, gender, area, education level, physical activity level, and age.

**Q:** How many data collectors were specifically involved in gathering that information?

**A:** A total of 1,200 data collectors were involved in the data collection process.

- _obesity, p. 3:_ “35 senior research fellows, and 1,200 data collectors were involved in data collection.”

### follow_up-010 · follow_up · medium

> _user:_ What were the three most common activities reported by non-PWD individuals related to weight, diet, and exercise?
> _assistant:_ The three most commonly reported activities were managing/losing weight, reducing calories or portion sizes, and walking for exercise.

**Q:** What other specific physical activities were listed as options for those who reported taking action?

**A:** Other listed activities included increasing the amount of exercise, taking medications, planning bariatric surgery, building more physical activity into daily activities, engaging in light-to-moderate physical activity, and engaging in vigorous physical activity.

- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 38:_ “increasing amount of exercise, taking medications, planning bariatric surgery”
- _National Diabetes Education Program National Diabetes Survey NNDS 2016 Final Report, p. 38:_ “engaging in light-tomoderate physical activity, and engaging in vigorous physical activity”

### unanswerable-001 · unanswerable · medium

**Q:** What is the recommended starting dose of metformin for a patient with newly diagnosed type 2 diabetes and normal renal function?

**A:** The documents do not contain this information.

- _why unanswerable:_ The provided excerpts discuss general guiding principles, lipid management, and A1C conversions, but do not specify pharmacological dosing guidelines for specific medications like metformin.

### unanswerable-002 · unanswerable · medium

**Q:** What were the primary outcomes of the UKPDS 33 trial regarding microvascular complications in patients with type 2 diabetes?

**A:** The documents do not contain this information.

- _why unanswerable:_ The documents reference general national standards and lipid management studies but do not cite or summarize the specific results of the UKPDS 33 clinical trial.

### unanswerable-003 · unanswerable · medium

**Q:** What are the specific dietary carbohydrate counting guidelines recommended for patients with type 1 diabetes using insulin pump therapy?

**A:** The documents do not contain this information.

- _why unanswerable:_ While the text mentions self-management education and general lifestyle modifications, it does not provide detailed technical guidance on carbohydrate counting or specific protocols for insulin pump users.

### unanswerable-004 · unanswerable · medium

**Q:** What is the recommended starting dose of empagliflozin for a patient with type 2 diabetes who has an eGFR below 45 mL/min?

**A:** The documents do not contain this information.

- _why unanswerable:_ The provided excerpts discuss general guiding principles, A1C conversion, and lipid management but do not list specific medication dosages or pharmacokinetic adjustments for individual drugs.

### unanswerable-005 · unanswerable · medium

**Q:** What were the primary outcome results of the SGLT1 trial regarding cardiovascular mortality in patients with type 1 diabetes?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document references general national standards and lipid study statistics but does not mention specific named clinical trials like SGLT1 or their specific cardiovascular mortality data.

### unanswerable-006 · unanswerable · medium

**Q:** How does the 2023 update to the ADA Standards of Care change the A1C target for pregnant women with pre-existing type 2 diabetes?

**A:** The documents do not contain this information.

- _why unanswerable:_ The excerpts are based on 2017 national standards and general 2014 guiding principles, and do not contain information about post-2017 updates or specific A1C targets for pregnant populations.

### unanswerable-008 · unanswerable · medium

**Q:** What were the primary outcomes of the DREAM trial regarding cardiovascular events in patients with impaired glucose tolerance?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document references the 2014 NDEP Guiding Principles and general A1C/glucose correlations, but does not cite or summarize the specific results of the DREAM clinical trial.

### unanswerable-009 · unanswerable · medium

**Q:** How does the prevalence of diabetes in the United States differ between rural and urban areas according to the latest CDC data?

**A:** The documents do not contain this information.

- _why unanswerable:_ The excerpts mention the financial and health impact of diabetes and some study populations, but they do not provide geographic breakdowns or specific prevalence statistics comparing rural versus urban areas.

### unanswerable-010 · unanswerable · medium

**Q:** What is the recommended initial dose of insulin glargine for a newly diagnosed patient with type 2 diabetes?

**A:** The documents do not contain this information.

- _why unanswerable:_ The provided excerpts discuss general guiding principles, self-management education, and lipid management, but do not contain specific pharmacological dosing guidelines for insulin.

### unanswerable-011 · unanswerable · medium

**Q:** How does the prevalence of type 1 diabetes in children compare to type 2 diabetes in adults in the United States?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document focuses on care principles and includes a specific study statistic about a 59-year-old population, but does not provide comparative epidemiological data on the relative prevalence of type 1 versus type 2 diabetes.

### unanswerable-012 · unanswerable · medium

**Q:** What is the recommended initial dose of metformin for adults with type 2 diabetes according to the 2016 survey?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document reports on patient experiences and survey responses regarding advice received, but it does not contain clinical guidelines or specific medication dosage recommendations.

### unanswerable-013 · unanswerable · medium

**Q:** How did the prevalence of type 1 diabetes in Canada change between 2012 and 2016?

**A:** The documents do not contain this information.

- _why unanswerable:_ The provided excerpts focus on type 2 diabetes, prediabetes, and general health behaviors, with no data or discussion regarding the prevalence trends of type 1 diabetes.

### unanswerable-014 · unanswerable · medium

**Q:** What were the findings of the UKPDS trial regarding the long-term effects of intensive blood glucose control?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document is a national survey report on patient-reported outcomes and behaviors, not a clinical trial summary, and contains no information about the UKPDS study results.

### unanswerable-015 · unanswerable · medium

**Q:** What is the recommended insulin dosage adjustment for a Type 1 diabetic patient who is experiencing recurrent hypoglycemic episodes during the night?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document is a survey report on patient behaviors and confidence levels, not a clinical guideline providing specific medical dosing or treatment protocols.

### unanswerable-016 · unanswerable · medium

**Q:** What were the key findings regarding diabetes prevalence in the National Diabetes Survey conducted in 2018?

**A:** The documents do not contain this information.

- _why unanswerable:_ The provided document is specifically the 2016 Final Report, so it does not contain data or findings from the 2018 survey cycle.

### unanswerable-017 · unanswerable · medium

**Q:** How does the cost of continuous glucose monitoring (CGM) devices impact insurance coverage policies for Medicare beneficiaries in the United States?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document focuses on patient-reported experiences, counseling received, and confidence in managing diabetes, rather than financial data, insurance policies, or device costs.

### unanswerable-018 · unanswerable · medium

**Q:** What was the prevalence of type 1 diabetes among children in rural areas of India in 2016?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document is the U.S. National Diabetes Survey (NNDS) and does not contain data on diabetes prevalence in India or rural populations outside the United States.

### unanswerable-020 · unanswerable · medium

**Q:** How did the incidence of gestational diabetes among pregnant women in Canada change between 2010 and 2015?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document focuses on the 2016 National Diabetes Survey in the U.S. and explicitly excludes gestational diabetes from its primary diagnostic questions, while also not covering Canadian data or the 2010-2015 timeframe.

### unanswerable-021 · unanswerable · medium

**Q:** What was the national prevalence rate of Type 2 diabetes in the United States according to the 2018 National Diabetes Survey?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document is the 2016 Final Report, so it does not contain data or statistics from the 2018 survey.

### unanswerable-022 · unanswerable · medium

**Q:** What are the recommended insulin dosing adjustments for patients with concurrent chronic kidney disease?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document focuses on survey results regarding patient behaviors, confidence, and counseling received, rather than providing specific clinical management guidelines or drug dosing protocols.

### unanswerable-023 · unanswerable · medium

**Q:** How did the percentage of adults with diabetes in Canada compare to the United States in 2016?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document is a report from the National Diabetes Education Program (a U.S. initiative) and does not provide comparative international statistics for Canada.

### unanswerable-025 · unanswerable · medium

**Q:** What are the specific dietary recommendations for managing gestational diabetes in obese pregnant women?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document focuses on the epidemiology and prevalence of obesity related to socioeconomic factors and physical activity, but does not discuss clinical management or dietary guidelines for gestational diabetes.

### unanswerable-026 · unanswerable · medium

**Q:** What is the recommended dosage of semaglutide for weight loss in patients with a BMI over 30?

**A:** The documents do not contain this information.

- _why unanswerable:_ The excerpts discuss general prevalence statistics and modifiable factors like education and activity levels, but contain no information about specific pharmacological treatments or drug dosages.

### unanswerable-028 · unanswerable · medium

**Q:** What is the recommended dosage of semaglutide for adults with obesity who have type 2 diabetes?

**A:** The documents do not contain this information.

- _why unanswerable:_ The document focuses on epidemiological prevalence data and modifiable risk factors like education and physical activity, but does not discuss specific pharmacological treatments or dosages.

### unanswerable-029 · unanswerable · medium

**Q:** How did the prevalence of obesity in the United States change between 2010 and 2020?

**A:** The documents do not contain this information.

- _why unanswerable:_ The text cites global WHO estimates from 2016 and mentions specific zones (like the eastern zone) without specifying the country as the United States or providing a longitudinal trend for the US specifically.
