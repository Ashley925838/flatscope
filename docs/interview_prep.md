# FlatScope — Resume & Interview Materials

## Resume Bullets (4 bullets, honest framing)

Pick 3-4 depending on which role you're applying for.

### For Data Analyst roles (emphasise SQL + analysis + insight):

> Built a full-stack analytics product on 233K Singapore HDB resale transactions
> (2017–2026), using PostgreSQL (star schema, window functions, CTEs) for data
> warehousing and pandas for statistical analysis of lease-decay pricing effects
> and town-level affordability trends

> Trained a Gradient Boosting regression model (R²=0.95, MAE=6% of median price)
> with SHAP interpretability to quantify how location, remaining lease, floor area,
> and building age each contribute to resale price

### For Junior Software Developer roles (emphasise full-stack + API):

> Developed a full-stack price prediction application with a FastAPI backend
> serving ML predictions via REST API and a React frontend featuring interactive
> Recharts dashboards and a SHAP-powered price explanation interface

> Designed a PostgreSQL star schema (dimension + fact tables) with a Python ETL
> pipeline processing 233K rows, and connected it to a React dashboard through
> 7 RESTful API endpoints including real-time price prediction with feature
> explanations

### Combined (for roles that span both):

> Built and deployed FlatScope, a full-stack analytics product analysing 233K
> HDB resale transactions: PostgreSQL star schema → pandas EDA → scikit-learn
> Gradient Boosting (R²=0.95) → FastAPI REST API → React dashboard with
> interactive SHAP price explanations


---

## 2-Minute Interview Demo Script

Use this when the interviewer says "Walk me through a project" or "Show me
something you've built."

### Opening (15 seconds)
"FlatScope is a data analytics product I built for Singapore HDB resale flat
prices. It analyses 233,000 real government transactions and predicts prices
with machine learning. Let me show you what it does."

### Demo the prediction (30 seconds)
[Open the Price Predictor tab]
"A user selects flat attributes — town, type, floor area, storey, lease year —
and gets an instant price prediction. But the key feature is the explanation
below: these green and red bars show exactly which factors pushed the price up
or down, and by how much. This uses SHAP values from the model."

[Point to the bars]
"For example, this flat in Ang Mo Kio — the location adds about $22K to the
base price, but the 1985 building age pulls it down by $89K. The model has an
R-squared of 0.95, meaning it explains 95% of price variance."

### Show the dashboard (30 seconds)
[Switch to Market Dashboard tab]
"The dashboard pulls live data from the same PostgreSQL database through the
API. Four key charts: the quarterly price trend shows a 52% increase since
2017. The town comparison is colour-coded by region — Central Area is the
most expensive at nearly $10,000 per square metre."

[Scroll to bottom charts]
"Two insights I'm most proud of: the lease decay chart shows that remaining
lease has a moderate but real effect on price. And the million-dollar flat
trend — they went from 0.2% of transactions in 2017 to over 7% in 2026."

### Technical depth (30 seconds)
"On the technical side: the data sits in PostgreSQL with a star schema —
a towns dimension table with region mapping joined to the transactions fact
table. The model is a scikit-learn Gradient Boosting pipeline with SHAP for
interpretability, served through FastAPI. The frontend is React with Recharts."

### Close (15 seconds)
"The main thing I learned is that building a deployed product is very different
from doing analysis in a notebook. You have to think about data types in the
schema, API response formats, and how the frontend consumes the data. That
end-to-end thinking is what I want to bring to this role."


---

## Common Interview Q&A

### Data Analyst Questions

**Q: Why did you choose PostgreSQL instead of just using pandas?**
A: Two reasons. First, at 233K rows, SQL with proper indexes is much faster
for aggregations than loading everything into pandas memory every time. Second,
for a deployed product, the API needs to run queries on demand — you can't
pre-compute everything. Also, using a real database let me demonstrate window
functions and CTEs, which are core skills for data analyst roles.

**Q: What was the most interesting insight you found?**
A: The million-dollar flat trend. In 2017, only 46 transactions (0.2%) crossed
$1 million. By 2025, it was 1,593 (6.4%). That's a 30x increase in proportion.
It tells a story about wealth concentration and market polarisation in Singapore
housing. I also found that the affordability gap between the most and least
expensive towns widened by $302 per square metre over the same period.

**Q: How did you handle the remaining_lease column?**
A: The raw data has it as text like "61 years 04 months". I wrote a regex
parser to convert it to total months (61×12+4=736), then derived a
remaining_lease_years column for the model. This transformation is important
because the model needs numeric features, and months gives finer granularity
than years for the lease-decay analysis.

**Q: Walk me through a SQL query you wrote.**
A: I wrote a CTE with RANK() window functions to compare each town's price
ranking in 2020 versus 2025. The query showed that Sembawang jumped 8 positions
— from rank 24 to rank 16 — which suggests the North region is catching up as
new developments mature. I also used LAG() to compute month-over-month median
price changes, and FILTER (WHERE ...) for the million-dollar flat trend.

**Q: What does an R² of 0.95 actually mean?**
A: It means the model explains 95% of the variance in resale prices. In
practical terms, the average prediction error (MAE) is about $30,000, which is
6% of the median price of $500,000. For context, the baseline linear regression
only achieved R²=0.865 with MAE of $53,000. The Gradient Boosting model reduced
the error by about 43%.

**Q: Why is Lease Start Year the top SHAP feature, not Location?**
A: Lease Start Year encodes multiple things simultaneously: building age,
design generation (older "New Generation" layouts vs modern "Premium Apartment"),
and neighbourhood maturity. A 1980 flat and a 2015 flat in the same town can
differ by $200K+. Location is second because the town effect, while large, is
partially captured by building era — newer towns like Punggol tend to have
newer buildings.


### Junior Software Developer Questions

**Q: Why FastAPI over Flask?**
A: FastAPI has automatic request validation through Pydantic models — I define
the expected input schema and it validates types, ranges, and required fields
before the code runs. It also generates interactive API documentation at /docs
for free. For this project specifically, the async support means the prediction
endpoint doesn't block while waiting for database queries on the stats endpoints.

**Q: How does the frontend communicate with the backend?**
A: The React app makes fetch() calls to the FastAPI backend. For the prediction,
it's a POST request with JSON body containing the flat attributes. The backend
validates the input, runs it through the sklearn pipeline, computes SHAP values,
groups them by original feature (undoing the one-hot encoding), and returns a
structured JSON response with the predicted price and explanation array. The
frontend renders the explanation as a horizontal bar chart with green for positive
effects and red for negative.

**Q: What is CORS and why did you need it?**
A: CORS (Cross-Origin Resource Sharing) is a browser security mechanism. During
development, the React app runs on port 5173 and the API on port 8000 — different
origins. Without CORS middleware on the backend, the browser blocks the frontend
from calling the API. I configured FastAPI's CORSMiddleware to allow requests from
the frontend origin.

**Q: How would you improve this project?**
A: Three things. First, add geocoding via Singapore's OneMap API to get lat/long
for each block, enabling a map visualisation. Second, add time-series features to
the model — the current model doesn't know about market momentum (prices rising
or falling). Third, proper deployment with Docker Compose and CI/CD via GitHub
Actions. The model file is about 50MB so I'd need to handle that through Git LFS
or a model registry.

**Q: You said you'd never used React before. What was the hardest part?**
A: Understanding the mental model of state and re-rendering. In traditional
programming, you update a variable and nothing happens. In React, calling
setResult() triggers a re-render of any component that uses that state. The
useEffect hook for loading data on mount was also new — you have to think about
when side effects should run relative to the render cycle. I leaned heavily on
documentation and kept the component structure simple: one form component, one
dashboard component, clean separation.
