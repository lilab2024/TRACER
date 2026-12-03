import pandas as pd
from methods.step06_metrics import evaluate, summarize
from files import NORMAL, ATTACK, read, save
if __name__ == '__main__':
    normal = read(NORMAL/'02_target_trimmed.txt')
    rows = []
    for run in range(1,6):
        try:
            result = evaluate(read(ATTACK/f'06_repaired_run_{run:02d}.txt'), normal)
            result['status'] = 'valid' if result['evaluation_rows'] else 'no_evaluation_rows'
        except ValueError as error:
            result = {'status':'invalid', 'reason':str(error)}
        rows.append({'run':run, **result})
    summary = summarize(rows)
    save(pd.DataFrame(rows), ATTACK/'07_metrics_each_run.txt')
    save(summary, ATTACK/'08_metrics_mean_std.txt')
    print(summary.to_string(index=False))
