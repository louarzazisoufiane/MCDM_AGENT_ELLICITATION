# LLM multi-agent Best-Worst Method (reproduction of Chen et al., Appl. Sci. 2026, 16, 6093)

## Architecture
```
main.py                  CLI (DeepSeek API)
bwm_llm/
  hierarchy.py           6 dimensions x 5 sub-criteria + the 7 comparison tasks (L1, C1..C6)
  agents.py              12 agent profiles + 3-part system prompt (expertise / BWM protocol / context)
  llm_client.py          DeepSeekClient, CachedClient (disk cache)
  judgments.py           JSON parsing + validation of one agent answer
  bwm.py                 BWM linear model (scipy.optimize.linprog, HiGHS) -> weights + xi*
  simulation.py          12 agents x 3 rounds x 7 tasks = 252 judgments, retries, thread pool
  analysis.py            geometric-mean aggregation (Eq.5-6), CV (Eq.8), Spearman (Eq.9), global weights (Eq.7)
  sensitivity.py         OAT +-10% / +-20% perturbations
  report.py              CSV tables, summary.md, figures
```

## Run
```bash
python -m pip install --index-url https://pypi.org/simple -r requirements.txt
```
Paste your DeepSeek API key into `.env` next to `main.py`:
```dotenv
DEEPSEEK_API_KEY=your-deepseek-api-key
```
Then run:
```bash
python main.py --model deepseek-v4-pro --rounds 3 --workers 2 --out results
```
Every API answer is cached in `.llm_cache/` (resumable and replayable); all agent answers with their
rationales are in `results/raw_judgments.jsonl`. Re-running with the same arguments does not call the API again.
Failures are printed as they happen. DeepSeek requests time out after 120 seconds by default; change this with
`--request-timeout-ms`. Use `--temperature -1` if your DeepSeek model does not accept a temperature parameter.

## Notes
- Agents never see each other's answers and rounds are independent calls (same prompt, sampling noise only).
- Invalid answers or xi* > 0.10 trigger up to `--max-retries` corrective re-asks.
- xi* is the optimum of the linear BWM model; the consistency ratio (xi*/CI) is also stored.
- Real DeepSeek runs will resemble the paper's ranking but will not match its numbers exactly.
