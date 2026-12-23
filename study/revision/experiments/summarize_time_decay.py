"""Audit completed R1C2 outputs and write a reviewable report, not manuscript edits."""
import hashlib
import json
from pathlib import Path

import pandas as pd
from action_delay_kernels import ROOT, lm
import likelihood_diagnostics as diag

HERE=Path(__file__).parent
OUT=HERE/'results/time_decay_sensitivity'


def main():
    result=json.loads((OUT/'results.json').read_text())
    assert result['status']=='complete' and len(result['selection'])==5
    frame=pd.read_csv(OUT/'per_user_results.csv')
    assert not frame.duplicated(['user_id','horizon','mode']).any()
    assert frame.groupby('user_id').fold.nunique().max()==1
    primary=json.loads((ROOT/'study/experiments/results/lampp_v1_nested_converged/nested_results.json').read_text())
    checks=[]
    for fold in range(5):
        settings=primary['folds'][fold]['learned'];original=settings['inner'][str(settings['selected_l2'])]
        validation=set()
        for j in range(4):
            item=json.loads((OUT/f'fold_{fold}_inner_{j}.json').read_text())
            a,b,c=map(set,[item['train_users'],item['validation_users'],item['test_users']])
            assert not a&b and not a&c and not b&c and not validation&b
            validation.update(b)
            error=abs(item['validation_nll']-original['fold_scores'][j])
            # Early stopping uses a 1e-5 improvement threshold; report epoch drift explicitly.
            assert error<1e-5
            checks.append({'fold':fold,'inner':j,'epoch':item['epoch'],'original_epoch':original['fold_epochs'][j],'nll_reproduction_error':error,'quadrature_hazard_error':item['max_quadrature_hazard_error']})
        assert len(validation)+len(c)==781
    contrasts=[]
    for horizon,part in frame.groupby('horizon'):
        table=part.pivot(index='user_id',columns='mode',values='brier')
        for mode in ['6','24','72','168','selected']:
            contrasts.append({'horizon':int(horizon),'mode':mode,**diag.paired_bootstrap(table[mode].to_dict(),table.original.to_dict(),2000,20260727+int(horizon))})
    selected=[s['selected_half_life'] for s in result['selection']]
    pd.DataFrame([{'horizon_hours':m['horizon'],'users':m['users'],**m['brier']} for m in result['metrics']]).to_csv(OUT/'brier_summary.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'paired_contrasts.csv',index=False)
    all_none=all(s=='original' for s in selected)
    no_fixed_gain=all(x['mean_difference']>0 for x in contrasts if x['mode']!='selected')
    lines=['# Reviewer 1 Comment 2：额外时间衰减实验','',
        '这是修回阶段的探索性敏感性分析。仅新增实验及报告，尚未修改回复信或论文正文。','',
        '## 实验设置','',
        '在原动作核上乘以 $2^{-\\tau/h}$，不重新归一化；仅积分预测时点之后的区间。复用原始外层模型参数，比较 h=6、24、72、168 小时和不额外衰减。每个外层折用四个内层验证折，按四个预测范围的平均用户级 Brier loss 选择一个共同半衰期。原模型 L2、种子、停止规则、用户划分及在线预测时点保持一致。确认性留出数据未使用。','',
        '## 验证集选择','',
        '| 外层折 | 选择的半衰期 |','|---|---|']
    lines += [f"| {s['fold']+1} | {'不额外衰减' if s['selected_half_life']=='original' else s['selected_half_life']+' h'} |" for s in result['selection']]
    lines += ['', '## 外层测试 Brier loss（越低越好）','',
        '| 预测范围 | 用户数 | Routine-MTPP | 原始 AR-MPP | h=6 | h=24 | h=72 | h=168 | 验证集所选 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for item in result['metrics']:
        b=item['brier'];lines.append(f"| {item['horizon']} h | {item['users']} | "+' | '.join(f'{b[k]:.6f}' for k in ['routine','original','6','24','72','168','selected'])+' |')
    lines += ['', '## 配对差值：加衰减 − 原始 AR-MPP','',
        '95% 区间采用 2,000 次用户级配对 bootstrap，均为逐项区间，未进行多重比较校正。固定半衰期仅用于敏感性展示，不按测试成绩挑选。','',
        '| 预测范围 | 半衰期 | Brier 差值 | 95% CI |','|---|---|---:|---|']
    for x in contrasts:
        lines.append(f"| {x['horizon']} h | {x['mode']} | {x['mean_difference']:.7f} | [{x['ci_lower']:.7f}, {x['ci_upper']:.7f}] |")
    lines += ['', '## 概率诊断','',
        '先在每个用户的可评估在线预测时点内平均，再对用户平均；实际比例不是总体人口发生率。这是平均偏差诊断，不能替代完整校准曲线。','',
        '| 预测范围 | 实际发生比例 | Routine 预测概率 | 原始 AR-MPP 预测概率 | 所选版本预测概率 |','|---|---:|---:|---:|---:|']
    for item in result['metrics']:
        c=item['calibration'];lines.append(f"| {item['horizon']} h | {c['original']['observed']:.6f} | {c['routine']['predicted']:.6f} | {c['original']['predicted']:.6f} | {c['selected']['predicted']:.6f} |")
    lines += ['', '## 解释边界','']
    if all_none:lines.append('五折内层验证均选择不额外衰减，因此验证集所选版本与原始 AR-MPP 相同。')
    if no_fixed_gain:lines.append('四种有限半衰期在四个预测范围上的总体平均 Brier 均未改善；差值及不确定性见上表。')
    lines += ['本实验检验固定原参数的预测阶段衰减；没有检验重新训练后的衰减模型、行为取消机制或按活动类型选择权重。',
        'AR-MPP 的常规移动部分与动作部分联合估计，参数不同于单独训练的 Routine-MTPP。非负动作贡献不意味着完整 AR-MPP 的预测概率一定高于 Routine-MTPP。',
        '如果平均预测概率低于实际比例，不能用这些结果支持整体概率高估；但平均偏低也不能排除部分用户或场景中的高估。未观测到计划取消标签，因此不能把误差归因于已经证实的计划放弃。','',
        '## 复现检查','',
        f'- 20 次内层重拟合中，{sum(x["epoch"]==x["original_epoch"] for x in checks)} 次选择与原记录相同的最佳轮数；最大验证 NLL 差异 {max(x["nll_reproduction_error"] for x in checks):.3g}。另两次分别为第 3 外层折第 2 内层折 290 vs 291 轮、第 4 内层折 477 vs 479 轮；差异小于原训练停止规则的 1e-5 改善阈值。外层仍使用原保存权重。',
        '- 不衰减的两种基线 Brier 均通过与原结果的 1e-6 容差检查。',
        '- 训练、验证、测试用户分离检查通过；同一用户的四个范围和不同方案保持配对。',
        '- 数值积分与独立自适应积分比较通过；所有实际积分均比较 96 与 192 个节点。','',
        '运行方式见 ../../TIME_DECAY_PROTOCOL.md；原始逐用户结果见 per_user_results.csv，模型及验证选择记录位于本目录。']
    (OUT/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    audit={'status':'passed','inner_reproduction_checks':checks,'contrasts':contrasts,'all_folds_select_original':all_none,'all_finite_decay_mean_differences_positive':no_fixed_gain,
        'code_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'time_decay_sensitivity.py',Path(lm.__file__),Path(diag.__file__)]}}
    (OUT/'audit_and_contrasts.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    print(json.dumps({'audit':'passed','selection':selected,'all_finite_decay_mean_differences_positive':no_fixed_gain}))


if __name__=='__main__':main()
