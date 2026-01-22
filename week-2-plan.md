🚀 EXECUTION BEGINS — WEEK 2 (FOUNDATION PHASE)

You already chose Option 2 earlier, so now we move into Week 2 with the identity correctly framed.

This week is about thinking like a Scientific Data Engineer, not a “data science student”.

🧠 WEEK 2 OBJECTIVE (VERY IMPORTANT)

Understand the system and the data as an engineer would.

Not:
❌ “Which model should I use?”
But:
✅ “How does this system behave, and how do I structure its data?”

If you do this well, everything later becomes easier.

📅 WEEK 2 TASKS (DO EXACTLY THIS)
⏱ Time budget

2–3 weekday sessions (~90 min each)

One Saturday deep block (2–3 hrs before badminton is perfect)

🔹 TASK 1 — DATASET SELECTION (1 session)

You will use one of these (pick ONE, no analysis paralysis):

Option A (Recommended, very realistic)

NASA Turbofan Engine Degradation Dataset (CMAPSS)
Why:

Widely used in industry demos

Sensor-rich

Failure-oriented

Easy to explain to German engineers

Option B

Industrial Machinery Anomaly Dataset (UCI / Kaggle)
Good but slightly less standard

👉 If unsure, choose Option A.

Deliverable:

Download dataset

Place in data/raw/

Add a short note in README: “Dataset source and description”

🔹 TASK 2 — DATA EXPLORATION NOTEBOOK (1–2 sessions)

Create:

notebooks/01_data_exploration.ipynb


Inside, focus ONLY on:

What sensors exist?

Units (or relative meaning)?

Time steps / cycles?

What does “normal” look like?

How does degradation appear?

NO modeling. NO ML.

Think like:

“If this were a real system, what would I want to monitor daily?”

Deliverables:

Plots of a few sensors over time

Short markdown notes answering:

Which signals drift?

Which are noisy?

Which look stable?

🔹 TASK 3 — ENGINEER’S SYSTEM NOTES (VERY IMPORTANT)

At the bottom of the notebook, write a short section:

“System Understanding Notes”

Answer in plain English:

What kind of system could this represent?

What might cause failures?

Which signals might be early indicators?

What would an operator care about?

This is interview gold.

🔹 TASK 4 — FIRST REFACTOR STEP (Saturday block)

Create:

src/data_loader.py


Put in:

A function to load raw data

Basic column naming

Return a clean DataFrame

This marks the shift from “analysis” → “engineering”.

Commit this.

✅ WEEK 2 SUCCESS CRITERIA

By end of Week 2:

 Dataset chosen and documented

 01_data_exploration.ipynb exists

 System notes written

 data_loader.py created

 At least 3 meaningful commits

If all boxes are checked → you are ahead of 90% of career switchers.