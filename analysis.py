# %% [markdown]
# # E-commerce sales trends and customer value
# **Business questions:** Which months generate the most and least revenue? Which categories contribute the most?
# How concentrated is customer spending, and which actions could a manager test?
#
# **Data disclosure:** This is an explicitly simulated practice dataset, permitted by the official Project 3 guide.
# The fictional store has seasonal demand, varied prices, repeat customers and category-specific demand.
# It is not a claim about an actual retailer and contains no real customer details.

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA = ROOT / "data"; DATA.mkdir(exist_ok=True)
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(2027)
n = 3600
months = pd.period_range("2025-01", "2025-12", freq="M")
monthly_weights = np.array([.068,.063,.071,.073,.078,.069,.077,.080,.076,.091,.123,.131])
chosen_month = rng.choice(np.arange(12), size=n, p=monthly_weights/monthly_weights.sum())
days = [months[int(i)].start_time + pd.Timedelta(days=int(rng.integers(0, months[int(i)].days_in_month))) for i in chosen_month]
categories = np.array(["Electronics","Home & Living","Fashion","Books & Stationery","Sports"])
category = rng.choice(categories, n, p=[.24,.25,.28,.14,.09])
category_price = {"Electronics":2600,"Home & Living":1250,"Fashion":900,"Books & Stationery":450,"Sports":1450}
unit_price = np.round([rng.lognormal(np.log(category_price[c]), .36) for c in category], 2)
quantity = rng.choice([1,2,3,4], n, p=[.67,.22,.08,.03])
discount = rng.choice([0,.05,.10,.15,.20], n, p=[.43,.19,.21,.12,.05])
client_ids = np.arange(1001, 1451)
weights = np.arange(1,len(client_ids)+1)**(-.70)
customer = rng.choice(client_ids,n,p=weights/weights.sum())
orders = pd.DataFrame({
    "order_id": [f"ORD-{i+1:05d}" for i in range(n)],
    "order_date": days, "customer_id": ["C"+str(x) for x in customer], "category": category,
    "quantity": quantity, "unit_price_inr": unit_price, "discount": discount
})
orders["revenue_inr"] = (orders.quantity*orders.unit_price_inr*(1-orders.discount)).round(2)
orders.to_csv(DATA/"simulated_orders.csv",index=False)
print("Generated simulated dataset:", orders.shape)
print(orders.head().to_string(index=False))

# %% [markdown]
# ## Quality checks and engineered date features
# Each row is a fictional order in one primary category; revenue is net of simulated item discounts,
# before taxes, refunds, and operating costs. IDs are artificial. No profit conclusions are possible.

# %%
df = pd.read_csv(DATA/"simulated_orders.csv", parse_dates=["order_date"])
print("DataFrame shape:",df.shape, "\nTypes:\n", df.dtypes.to_string())
print("Missing values:\n",df.isna().sum().to_string(), "\nDuplicate rows:",df.duplicated().sum())
assert df.order_id.is_unique and not df.isna().any().any()
assert (df.revenue_inr > 0).all()
assert np.allclose(df.revenue_inr, (df.quantity*df.unit_price_inr*(1-df.discount)).round(2))
df["month"] = df.order_date.dt.to_period("M")
df["weekday"] = df.order_date.dt.day_name()
df["quarter"] = df.order_date.dt.to_period("Q")
print("\nFeature sample:\n",df[["order_date","month","weekday","quarter","revenue_inr"]].head().to_string(index=False))

# %% [markdown]
# ## Monthly revenue, growth and category pivot
# Month-on-month growth is undefined for the first month. Compare aggregate and per-order values.

# %%
monthly = df.groupby("month")["revenue_inr"].agg(Revenue="sum", Orders="count").sort_index()
monthly["MoM growth (%)"] = monthly.Revenue.pct_change()*100
by_cat = df.groupby("category")["revenue_inr"].agg(Revenue="sum", Average_order="mean", Orders="count").sort_values("Revenue",ascending=False)
by_cat["Revenue_share_pct"]=100*by_cat.Revenue/by_cat.Revenue.sum()
pivot = pd.pivot_table(df,index="month",columns="category",values="revenue_inr",aggfunc="sum",fill_value=0)
weekday = df.groupby("weekday").revenue_inr.agg(["sum","count"]).reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
quarter = df.groupby("quarter").revenue_inr.sum()
best, worst = monthly.Revenue.idxmax(), monthly.Revenue.idxmin()
print("\nMonthly trend (INR):\n",monthly.round(2).to_string())
print("\nBy category:\n",by_cat.round(2).to_string())
print("\nMonth × category revenue:\n",pivot.round(0).to_string())
print("\nQuarter revenue:\n",quarter.round(2).to_string())
assert np.isclose(pivot.to_numpy().sum(),df.revenue_inr.sum())
for name,table in [("monthly_revenue",monthly),("category_summary",by_cat),("month_category_pivot",pivot),("weekday_summary",weekday),("quarter_summary",quarter)]:
    table.to_csv(OUT/f"{name}.csv")

# %% [markdown]
# ## Customer concentration
# Rank by revenue, round the top 10% customer count up, and calculate share of total spend.
# This is a descriptive Pareto-style concentration check, not a churn model.

# %%
customers=df.groupby("customer_id").revenue_inr.agg(Spend="sum",Orders="count").sort_values("Spend",ascending=False)
top_count=int(np.ceil(len(customers)*.10))
top_share=customers.head(top_count).Spend.sum()/customers.Spend.sum()
customers["Cumulative_share_pct"]=100*customers.Spend.cumsum()/customers.Spend.sum()
customers.to_csv(OUT/"customer_spend.csv")
print(f"{len(customers)} customers; top {top_count} ({top_count/len(customers):.1%}) account for {top_share:.1%} of simulated revenue.")
print(customers.head(10).round(2).to_string())

# %% [markdown]
# ## Visualize the trends
# INR lakhs = 100,000 INR. Mark the highest and lowest revenue months; category bar chart keeps the zero baseline.

# %%
sns.set_theme(style="whitegrid",palette="colorblind")
fig,ax=plt.subplots(figsize=(10.8,5.8))
x=np.arange(len(monthly)); y=monthly.Revenue.to_numpy()/1e5
ax.plot(x,y,marker="o",linewidth=2.4,color="#176B8D")
for month,color,label in [(best,"#176B8D","Highest"),(worst,"#C27A37","Lowest")]:
    idx=monthly.index.get_loc(month)
    ax.scatter(idx,y[idx],color=color,s=85,zorder=3)
    ax.annotate(f"{label}: INR {y[idx]:.2f} L",(idx,y[idx]),xytext=(-10,12) if label=="Highest" else (10,-18), textcoords="offset points",ha="right" if label=="Highest" else "left",color=color,fontweight="bold")
ax.set_xticks(x, [m.strftime("%b") for m in monthly.index])
ax.set(title="Simulated revenue peaks during the year-end demand period",xlabel="Month (2025)",ylabel="Net order revenue (INR lakh)",ylim=(0,y.max()*1.20))
fig.tight_layout(); fig.savefig(OUT/"monthly_revenue.png",dpi=170,bbox_inches="tight"); plt.show(); plt.close(fig)

fig,ax=plt.subplots(figsize=(9,5.5))
vals=by_cat.Revenue.sort_values()/1e5
bars=ax.barh(vals.index,vals,color="#26759B")
ax.bar_label(bars,labels=[f"{v:.1f} L" for v in vals],padding=5)
ax.set(title="Category contribution in the simulated store",xlabel="Revenue (INR lakh)",xlim=(0,vals.max()*1.18))
fig.tight_layout();fig.savefig(OUT/"category_revenue.png",dpi=170,bbox_inches="tight");plt.show();plt.close(fig)

fig,ax=plt.subplots(figsize=(9,5.5))
xx=np.arange(1,len(customers)+1)/len(customers)*100
ax.plot(np.r_[0,xx],np.r_[0,customers.Cumulative_share_pct],color="#176B8D",linewidth=2.5)
ax.plot([0,100],[0,100],"--",color="#A2A8B0",label="Equal spending")
ax.scatter(top_count/len(customers)*100,top_share*100,color="#C27A37",s=80,zorder=3)
ax.annotate(f"Top {top_count} customers: {top_share:.1%}", (top_count/len(customers)*100,top_share*100),xytext=(15,6),textcoords="offset points")
ax.set(title="Revenue is concentrated among top-spending customers",xlabel="Customers ranked by spending (%)",ylabel="Cumulative revenue (%)",xlim=(0,100),ylim=(0,100));ax.legend()
fig.tight_layout();fig.savefig(OUT/"customer_concentration.png",dpi=170,bbox_inches="tight");plt.show();plt.close(fig)

# %% [markdown]
# ## One-page business brief
# Recommendations are conditional experiments for the fictional business, backed by the simulated numbers.

# %%
total=df.revenue_inr.sum()
category_top=by_cat.index[0]
best_rev=monthly.loc[best,"Revenue"]; worst_rev=monthly.loc[worst,"Revenue"]
brief=f"""# Business brief: e-commerce sales and customer value

## Context
Practice analysis of {len(df):,} **simulated** orders, January–December 2025; {len(customers)} fictional customers. Revenue excludes taxes and costs. Results describe the generated assumptions, not a real business.

## Key findings
- Total modeled revenue: INR {total:,.0f} from {len(df):,} orders (mean order: INR {df.revenue_inr.mean():,.0f}).
- Highest month: {best.strftime('%B')} (INR {best_rev:,.0f}); lowest: {worst.strftime('%B')} (INR {worst_rev:,.0f}).
- {category_top} leads with INR {by_cat.iloc[0].Revenue:,.0f} ({by_cat.iloc[0].Revenue_share_pct:.1f}% of revenue).
- Top {top_count} customers ({top_count/len(customers):.1%}) account for {top_share:.1%} of modeled revenue.

## Recommendations
1. Prepare a small demand-capacity pilot ahead of {best.strftime('%B')}, when modeled revenue is {best_rev/worst_rev:.1f}× the lowest month. Validate inventory and fulfillment capacity before expanding.
2. Trial targeted promotions in {worst.strftime('%B')} with a control group; the simulated gap versus peak month is INR {best_rev-worst_rev:,.0f}. Measure incremental revenue after promotional cost.
3. Test retention rewards for the {top_count} highest-spending customers ({top_share:.1%} of revenue), while protecting margins and comparing to a holdout group. Prioritize {category_top} assortment review because it contributes {by_cat.iloc[0].Revenue_share_pct:.1f}%.

## Next steps
Replace the fictional orders with authorized real records; account for returns, cost and margin; repeat analysis over multiple years and validate promotions before taking business action.
"""
print(brief)
(OUT/"business_brief.md").write_text(brief,encoding="utf-8")
