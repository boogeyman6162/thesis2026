# Thesis-এর ঠিক হওয়া সিদ্ধান্ত (২ জানুয়ারি ২০২৭)

**File:** `master_code/COLAB_SYSTEM_FINAL.ipynb` (৪টা feature-এর হিসাব বসানো আছে)

## Design
- AI4I 2020 থেকে সব feature আর label। PMDI থেকে শুধু `System`।
- Model-এর input ৬টা: Type, Speed, Torque, Wear, Air, Process। ভেতরে ৩টা হিসাব: Process - Air, Torque x Speed, Torque x Wear।
- **মাপার feature ৪টা।** Type আগে থেকে জানা, Tool wear মিনিট যোগ করে গোনা (L = 2, M = 3, H = 5)। দুটোই model ব্যবহার করে, কিন্তু মাপা হয় না।
- ধাপ ১: Speed, Torque মাপা। Normal না suspicious। কখনো failure বলে না।
- ধাপ ২ (suspicious হলে): Air, Process মাপা। Normal না failure।
- প্রতিটা System-এর প্রথম row: সরাসরি ৪টাই মাপা, ফলেও গোনা হয়। Training-এ প্রথম row-এরও দুটো view থাকে।
- Suspicion limit: সবচেয়ে risky 10% (গড়ে 0.038)। Alarm limit: normal-এর 1% (গড়ে 0.208)। Percentage গবেষক ঠিক করেন, মান train data থেকে আসে।
- System দিয়ে 5-fold, ৫ বার = ২৫ test। Main model Random Forest। SHAP আর LIME শুধু এটার জন্য।
- নাম: "Average Measured Features"। "5 sensors" লেখা যাবে না।

## Result (Random Forest)
| পদ্ধতি | Average Measured Features | Recall | Accuracy | Precision | F1 | False alarm |
|---|---|---|---|---|---|---|
| শুধু ২টা | 2.02 | 82.83 | 98.52 | 75.87 | 79.19 | 0.93 |
| Two-step | 2.20 | 85.60 | 98.66 | 77.35 | 81.25 | 0.88 |
| সবসময় ৪টা | 4.00 | 85.96 | 98.66 | 77.21 | 81.34 | 0.89 |

## ৫ থেকে ৪ করতে Colab-এ বদলানো ৬টা line
- Block 3: `count = np.where(visit[rows] == 0, 4, 2)`
- Block 3: `last, count = rows, np.full(len(rows), 4)`
- Block 3: `count[first] = 4`
- Block 15: paper row-এর শেষ মান `5` থেকে `4`
- Block 16: `run("Always 4 features", rf_model, mode="all")`
- Block 16: `"Always 4 features": all_results["Always 4 features"]`

## মনে রাখার যাচাই আর limitation
- Suspicious 5%, 10%, 20% নিলে recall 85.43, 85.60, 85.84 (`experiment/suspicion_share`)। 10% সেরা বলে প্রমাণ হয়নি, এটা বেছে নেওয়া।
- এলোমেলো 10%-এ বাকিগুলো মাপলেও recall 85.13। তাই "সন্দেহ দেখে বাছাই সেরা" দাবি করা যাবে না।
- পরপর নম্বরের row একসাথে test-এ রাখলে recall প্রায় 80-তে নামে।
- Data synthetic। ৩টা হিসাব failure formula-র সাথে মেলে। Recall 2020 paper-এর (86.73) চেয়ে কম। System আসলে tool-এর জীবনকাল।

## স্যারের প্রশ্ন: Air, Process প্রতিবার মাপছ না কেন?
- **এক লাইন:** তাপমাত্রা 90% কম মেপেও ৩৩৯টা failure-এ গড়ে মাত্র ১টা বেশি মিস হয়, তাই প্রতিবার মাপার দরকার পড়ে না।
- ১০,০০০ inspection-এ তাপমাত্রা মাপা: সবসময় মাপলে ২০,০০০ বার, two-step-এ প্রায় ২,০০০ বার।
- গড়ে ধরা পড়া failure: শুধু ২টা 280.8, two-step 290.2, সবসময় ৪টা 291.4।
- কারণ: পরের inspection-এ গড় বদল Air 0.04 K, Process 0.06 K (correlation 0.999)। Speed 180 rpm, Torque 11 Nm (correlation প্রায় 0)। একই System-এর ভেতরে মাপা।
- একদম বাদ দিই না কেন: heat failure ধরতে তাপমাত্রা লাগে।
- লাভ কোথায়: হাতে মাপা বা battery-চালিত wireless sensor। Sensor সবসময় চালু থাকলে লাভ কম।
- বলা যাবে না: "মাপতে বেশি সময় লাগে", "এত টাকা বাঁচে"। Dataset-এ এই তথ্য নেই।

## Framework-এর box
- Step 1: Measure Speed, Torque। Known: Type। Calculated: Tool wear। Carried forward: last measured Air, Process।
- Step 2 (only if suspicious): Measure Air, Process। Wear এখানে মাপা হয় না, কিন্তু model দুই ধাপেই ব্যবহার করে।
- শব্দ: "4-feature view", "remaining 2 features", "2.20 of 4"।

## বাকি
- Framework-এর ছবিগুলো পুরনো, Step 2 থেকে Wear-এর মাপা বাদ দিতে হবে।
- `Thesis_Two_Step_Inspection.pdf` ৪ feature-এর সিদ্ধান্তের আগে বানানো, তাই নতুন হিসাবে বদলাতে হবে।
- PPT পুরনো design-এর।
- স্যারের approval।
