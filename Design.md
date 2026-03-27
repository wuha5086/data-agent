SQL can do basic aggregation and comparison, but for real analytical depth (trend decomposition, statistical testing, forecasting, outlier detection), Python is far superior. The challenge you're identifying is real: **how do you build a Python tool when the data shape is unpredictable?**

## The Core Problem

```
SQL tool:  "SELECT ..." → fixed schema output → easy
Python tool: ??? → input could be 3 columns or 30 → how to define the tool?
```

## Solution: Pass Data as JSON, Let Python Figure Out the Schema

The trick is: **don't try to define the input schema rigidly.** Pass the raw data as a JSON string, and let the Python code introspect the DataFrame:

### Pattern 1: Generic Python Analyst Tool (Code Interpreter Style)

```python
@tool(approval_mode="never_require")
def run_python_analysis(
    data_json: Annotated[str, Field(description="JSON data from a previous SQL query result")],
    analysis_code: Annotated[str, Field(description="""
        Python code to execute. Available variables:
        - df: pandas DataFrame loaded from the JSON data
        - pd, np, scipy.stats, sklearn available as imports
        Must assign final result to a variable called 'result' (str).
    """)],
) -> str:
    """Execute Python analysis code on the provided data. Returns the 'result' variable."""
    import pandas as pd
    import numpy as np
    from scipy import stats
    
    df = pd.DataFrame(json.loads(data_json))
    
    # Sandbox the execution
    local_vars = {"df": df, "pd": pd, "np": np, "stats": stats, "json": json}
    exec(analysis_code, {"__builtins__": {}}, local_vars)  # restricted builtins
    
    return str(local_vars.get("result", "No 'result' variable was set."))
```

**How the LLM uses it:**

The LLM first calls `execute_sql` to get data, then writes Python code on the fly:

```python
# LLM generates this analysis_code:
"""
# Detect seasonality using autocorrelation
from scipy.stats import pearsonr

result_parts = []
for col in df.select_dtypes(include=[np.number]).columns:
    if len(df) >= 12:
        autocorr = df[col].autocorrelate(12)
        result_parts.append(f"{col}: 12-month autocorrelation = {autocorr:.3f}")

result = "\n".join(result_parts)
"""
```

> [!CAUTION]
> **Security risk:** `exec()` with LLM-generated code is dangerous in production. See Pattern 3 below for the safe alternative.

### Pattern 2: Pre-Built Analysis Functions (Safer, Recommended)

Instead of letting the LLM write arbitrary code, provide **analysis primitives** that work on any DataFrame shape:

```python
@tool(approval_mode="never_require")
def statistical_summary(
    data_json: Annotated[str, Field(description="JSON data from SQL query")],
    group_by: Annotated[str, Field(description="Optional column to group by, or empty")] = "",
) -> str:
    """Generate statistical summary of all numeric columns in the data."""
    import pandas as pd
    df = pd.DataFrame(json.loads(data_json))
    
    if group_by and group_by in df.columns:
        summary = df.groupby(group_by).describe().to_json()
    else:
        summary = df.describe().to_json()
    return summary


@tool(approval_mode="never_require")
def correlation_analysis(
    data_json: Annotated[str, Field(description="JSON data from SQL query")],
    target_column: Annotated[str, Field(description="The column you want to explain (dependent variable)")],
) -> str:
    """Find which columns correlate most strongly with the target column."""
    import pandas as pd
    import numpy as np
    
    df = pd.DataFrame(json.loads(data_json))
    numeric = df.select_dtypes(include=[np.number])
    
    if target_column not in numeric.columns:
        return f"Error: '{target_column}' is not a numeric column. Available: {list(numeric.columns)}"
    
    correlations = numeric.corr()[target_column].drop(target_column).sort_values(key=abs, ascending=False)
    
    result = {col: {"correlation": round(r, 3), 
                     "strength": "strong" if abs(r) > 0.7 else "moderate" if abs(r) > 0.4 else "weak"}
              for col, r in correlations.items()}
    return json.dumps(result)


@tool(approval_mode="never_require")
def time_series_decompose(
    data_json: Annotated[str, Field(description="JSON data with a date column and a value column")],
    date_column: Annotated[str, Field(description="Name of the date/period column")],
    value_column: Annotated[str, Field(description="Name of the numeric value column")],
) -> str:
    """Decompose a time series into trend, seasonal, and residual components."""
    import pandas as pd
    from statsmodels.tsa.seasonal import seasonal_decompose
    
    df = pd.DataFrame(json.loads(data_json))
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.sort_values(date_column).set_index(date_column)
    
    if len(df) < 4:
        return json.dumps({"error": "Need at least 4 data points for decomposition"})
    
    period = min(12, len(df) // 2)
    decomp = seasonal_decompose(df[value_column], period=period, extrapolate_trend='freq')
    
    return json.dumps({
        "trend_direction": "up" if decomp.trend.iloc[-1] > decomp.trend.iloc[0] else "down",
        "trend_change_pct": round((decomp.trend.iloc[-1] / decomp.trend.iloc[0] - 1) * 100, 2),
        "seasonal_strength": round(1 - decomp.resid.var() / (decomp.seasonal + decomp.resid).var(), 3),
        "recent_residuals_are_negative": bool(decomp.resid.iloc[-3:].mean() < 0),
        "interpretation": "Recent performance is below trend" if decomp.resid.iloc[-3:].mean() < 0 
                          else "Recent performance is above trend"
    })


@tool(approval_mode="never_require")
def outlier_detection(
    data_json: Annotated[str, Field(description="JSON data")],
    value_column: Annotated[str, Field(description="Column to check for outliers")],
    label_column: Annotated[str, Field(description="Column to use as labels for outlier identification")],
) -> str:
    """Detect outliers using IQR method and return flagged rows."""
    import pandas as pd
    df = pd.DataFrame(json.loads(data_json))
    
    Q1 = df[value_column].quantile(0.25)
    Q3 = df[value_column].quantile(0.75)
    IQR = Q3 - Q1
    
    outliers = df[(df[value_column] < Q1 - 1.5*IQR) | (df[value_column] > Q3 + 1.5*IQR)]
    
    return json.dumps({
        "total_rows": len(df),
        "outlier_count": len(outliers),
        "outliers": outliers[[label_column, value_column]].to_dict(orient="records"),
        "bounds": {"lower": round(Q1 - 1.5*IQR, 2), "upper": round(Q3 + 1.5*IQR, 2)}
    })


@tool(approval_mode="never_require")
def forecast_next_periods(
    data_json: Annotated[str, Field(description="JSON time series data")],
    date_column: Annotated[str, Field(description="Date column name")],
    value_column: Annotated[str, Field(description="Value column name")],
    periods_ahead: Annotated[int, Field(description="Number of periods to forecast")] = 3,
) -> str:
    """Simple forecast using linear regression + confidence interval."""
    import pandas as pd
    import numpy as np
    
    df = pd.DataFrame(json.loads(data_json))
    df = df.sort_values(date_column)
    y = df[value_column].values
    X = np.arange(len(y))
    
    slope, intercept = np.polyfit(X, y, 1)
    
    future_X = np.arange(len(y), len(y) + periods_ahead)
    forecast = slope * future_X + intercept
    
    residuals = y - (slope * X + intercept)
    std_err = np.std(residuals)
    
    return json.dumps({
        "forecast": [round(f, 2) for f in forecast],
        "confidence_interval_95": [[round(f - 1.96*std_err, 2), round(f + 1.96*std_err, 2)] for f in forecast],
        "trend_per_period": round(slope, 2),
        "r_squared": round(1 - np.sum(residuals**2) / np.sum((y - y.mean())**2), 3)
    })
```

### Pattern 3: Azure AI Code Interpreter (Best for Production)

MAF integrates with Azure AI's **Code Interpreter** — a sandboxed Python execution environment:

```python
from agent_framework.azure import AzureAIAgent

# AzureAIAgent supports built-in code interpreter sessions
agent = AzureAIAgent(
    client=azure_ai_client,
    name="analyst",
    instructions="You are a data analyst. Use code interpreter for complex analysis.",
    code_interpreter=True,  # Sandboxed Python execution on Azure
)
```

The LLM writes and runs arbitrary Python in a **secure sandbox** — no `exec()` risk. This is the production-grade solution for variable data shapes.

---

## The Recommended Combo: SQL → Python Pipeline

```
User: "Why did revenue drop this month?"
    ↓
1. execute_sql → raw data as JSON
    ↓
2. revenue_bridge → volume/price/mix math (SQL, reliable)
    ↓
3. time_series_decompose → is this a trend? (Python, flexible)
    ↓
4. correlation_analysis → what factors correlate? (Python)
    ↓
5. outlier_detection → any anomalies? (Python)
    ↓
6. create_chart → waterfall + trend line (Python)
    ↓
7. LLM narrates the executive summary
```

**SQL for data retrieval and basic math. Python for everything statistical.** The LLM's job is to chain them in the right order and tell the story.

> [!TIP]
> **The key insight:** You don't need to pre-define the data schema in the Python tools. The tools take `data_json: str` as input and use `pd.DataFrame(json.loads(data_json))` — pandas auto-detects the columns and types. The LLM just needs to tell the tool *which column* to analyze, which it can figure out from the SQL result.