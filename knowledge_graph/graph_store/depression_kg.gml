graph [
  directed 1
  node [
    id 0
    label "MDD"
    type "Disorder"
    name "Major Depressive Disorder"
  ]
  node [
    id 1
    label "SYM_ANHEDONIA"
    type "Symptom"
    name "Anhedonia"
  ]
  node [
    id 2
    label "SYM_LOW_MOOD"
    type "Symptom"
    name "Depressed Mood"
  ]
  node [
    id 3
    label "SYM_SLEEP"
    type "Symptom"
    name "Sleep Disturbance"
  ]
  node [
    id 4
    label "SYM_FATIGUE"
    type "Symptom"
    name "Fatigue"
  ]
  node [
    id 5
    label "SYM_APPETITE"
    type "Symptom"
    name "Appetite Change"
  ]
  node [
    id 6
    label "SYM_GUILT"
    type "Symptom"
    name "Worthlessness or Guilt"
  ]
  node [
    id 7
    label "SYM_CONCENTRATION"
    type "Symptom"
    name "Concentration Problems"
  ]
  node [
    id 8
    label "SYM_PSYCHOMOTOR"
    type "Symptom"
    name "Psychomotor Changes"
  ]
  node [
    id 9
    label "SEV_MINIMAL"
    type "Severity_Level"
    name "Minimal"
  ]
  node [
    id 10
    label "SEV_MODERATE"
    type "Severity_Level"
    name "Moderate"
  ]
  node [
    id 11
    label "SEV_SEVERE"
    type "Severity_Level"
    name "Severe"
  ]
  node [
    id 12
    label "RF_FAMILY"
    type "Risk_Factor"
    name "Family History of Depression"
  ]
  node [
    id 13
    label "RF_CHRONIC"
    type "Risk_Factor"
    name "Chronic Illness"
  ]
  node [
    id 14
    label "RF_LOSS"
    type "Risk_Factor"
    name "Recent Bereavement"
  ]
  node [
    id 15
    label "RF_SUBSTANCE"
    type "Risk_Factor"
    name "Substance Use"
  ]
  node [
    id 16
    label "RF_ISOLATION"
    type "Risk_Factor"
    name "Social Isolation"
  ]
  node [
    id 17
    label "COM_ANXIETY"
    type "Comorbidity"
    name "Anxiety Disorder"
  ]
  node [
    id 18
    label "COM_PTSD"
    type "Comorbidity"
    name "Post-Traumatic Stress Disorder"
  ]
  node [
    id 19
    label "COM_EATING"
    type "Comorbidity"
    name "Eating Disorder"
  ]
  node [
    id 20
    label "COM_SUBSTANCE"
    type "Comorbidity"
    name "Substance Use Disorder"
  ]
  node [
    id 21
    label "CRT_DSM5_A1"
    type "Criteria"
    name "DSM-5 Criterion A1 (Depressed mood)"
  ]
  node [
    id 22
    label "CRT_DSM5_A2"
    type "Criteria"
    name "DSM-5 Criterion A2 (Anhedonia)"
  ]
  node [
    id 23
    label "CRT_DSM5_A3"
    type "Criteria"
    name "DSM-5 Criterion A3 (Weight/appetite change)"
  ]
  node [
    id 24
    label "CRT_DSM5_A4"
    type "Criteria"
    name "DSM-5 Criterion A4 (Sleep disturbance)"
  ]
  node [
    id 25
    label "CRT_DSM5_A5"
    type "Criteria"
    name "DSM-5 Criterion A5 (Psychomotor agitation/retardation)"
  ]
  node [
    id 26
    label "INS_PHQ8"
    type "Screening_Instrument"
    name "PHQ-8"
  ]
  node [
    id 27
    label "INS_PHQ9"
    type "Screening_Instrument"
    name "PHQ-9"
  ]
  node [
    id 28
    label "INS_BDI2"
    type "Screening_Instrument"
    name "BDI-II"
  ]
  node [
    id 29
    label "INS_HAMD"
    type "Screening_Instrument"
    name "HAM-D"
  ]
  edge [
    source 0
    target 1
    relation "HAS_SYMPTOM"
  ]
  edge [
    source 0
    target 2
    relation "HAS_SYMPTOM"
  ]
  edge [
    source 0
    target 3
    relation "HAS_SYMPTOM"
  ]
  edge [
    source 0
    target 4
    relation "HAS_SYMPTOM"
  ]
  edge [
    source 0
    target 5
    relation "HAS_SYMPTOM"
  ]
  edge [
    source 0
    target 6
    relation "HAS_SYMPTOM"
  ]
  edge [
    source 0
    target 7
    relation "HAS_SYMPTOM"
  ]
  edge [
    source 0
    target 8
    relation "HAS_SYMPTOM"
  ]
  edge [
    source 0
    target 21
    relation "REQUIRES_CRITERIA"
  ]
  edge [
    source 0
    target 22
    relation "REQUIRES_CRITERIA"
  ]
  edge [
    source 0
    target 23
    relation "REQUIRES_CRITERIA"
  ]
  edge [
    source 0
    target 24
    relation "REQUIRES_CRITERIA"
  ]
  edge [
    source 0
    target 25
    relation "REQUIRES_CRITERIA"
  ]
  edge [
    source 0
    target 17
    relation "ASSOCIATED_WITH"
  ]
  edge [
    source 0
    target 18
    relation "ASSOCIATED_WITH"
  ]
  edge [
    source 0
    target 19
    relation "ASSOCIATED_WITH"
  ]
  edge [
    source 0
    target 20
    relation "ASSOCIATED_WITH"
  ]
  edge [
    source 0
    target 26
    relation "ASSESSED_BY"
  ]
  edge [
    source 0
    target 27
    relation "ASSESSED_BY"
  ]
  edge [
    source 0
    target 28
    relation "ASSESSED_BY"
  ]
  edge [
    source 0
    target 29
    relation "ASSESSED_BY"
  ]
  edge [
    source 1
    target 9
    relation "INDICATES_SEVERITY"
  ]
  edge [
    source 2
    target 10
    relation "INDICATES_SEVERITY"
  ]
  edge [
    source 3
    target 9
    relation "INDICATES_SEVERITY"
  ]
  edge [
    source 4
    target 10
    relation "INDICATES_SEVERITY"
  ]
  edge [
    source 5
    target 9
    relation "INDICATES_SEVERITY"
  ]
  edge [
    source 6
    target 11
    relation "INDICATES_SEVERITY"
  ]
  edge [
    source 7
    target 10
    relation "INDICATES_SEVERITY"
  ]
  edge [
    source 8
    target 11
    relation "INDICATES_SEVERITY"
  ]
  edge [
    source 12
    target 0
    relation "INCREASES_RISK"
  ]
  edge [
    source 13
    target 0
    relation "INCREASES_RISK"
  ]
  edge [
    source 14
    target 0
    relation "INCREASES_RISK"
  ]
  edge [
    source 15
    target 0
    relation "INCREASES_RISK"
  ]
  edge [
    source 16
    target 0
    relation "INCREASES_RISK"
  ]
]
