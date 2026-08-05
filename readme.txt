====================================================================
02_model_prediction  说明文件 / README
====================================================================
无创血红蛋白（Hb）估计 —— 算法模型工程（可公开复现）
Non-invasive Hemoglobin (Hb) Estimation - Modelling Pipeline (public)

本文件夹用于：基于 AS7265x 18 通道指端漫反射光谱（130 例，每例 60 帧），
构建并严格评价无创血红蛋白浓度估计模型。
This folder provides the modelling pipeline that estimates hemoglobin (Hb)
from 18-channel fingertip diffuse-reflectance spectra (130 subjects,
60 frames each), with a statistically rigorous nested cross-validation.

本包为"公开版"：核心建模结果可仅凭本文件夹完全复现；数据审计与 60 帧
序列质量分析需要受限的逐受试者原始数据（见下文"数据说明"）。
This is the PUBLIC package: the core modelling results are fully reproducible
from this folder alone; the raw-data audit and 60-frame sequence-quality
analyses additionally require the restricted per-subject raw data (see DATA).

--------------------------------------------------------------------
一、文件夹功能 / Folder purpose
--------------------------------------------------------------------
18波长原始信号(130例, 每例60帧)
  -> 样本级输入 (各通道算术平均, model_input_samples.csv)
  -> 固定44维物理可解释特征 (18原始 + 18均值归一化 + 8生理/光谱指数)
  -> 三个候选特征面板: raw18 / raw_normalized36 / full44
  -> 五种模型族: PLSR, PCR-Ridge, Ridge, ElasticNet, BayesianRidge
  -> 3次重复嵌套交叉验证 (内层4折选择面板/模型/超参, 外层5折评价)
  -> 折外(OOF)预测、回归/一致性/置换重要性/不确定性分析
  -> 部署模型 (deployment_model.joblib) 与新样本预测

Raw 18-wavelength signals (130 subjects x 60 frames)
  -> Subject-level input (per-channel arithmetic mean)
  -> Fixed 44 physically interpretable features (18 raw + 18 mean-normalized
     + 8 physiology/spectral indices)
  -> Three candidate feature panels: raw18 / raw_normalized36 / full44
  -> Five model families: PLSR, PCR-Ridge, Ridge, ElasticNet, BayesianRidge
  -> Three-repeat nested cross-validation (inner 4-fold selects panel/model/
     hyperparameters; outer 5-fold evaluates)
  -> Out-of-fold (OOF) predictions, regression/agreement/permutation-
     importance/uncertainty analyses
  -> Deployment model (deployment_model.joblib) and new-sample prediction

--------------------------------------------------------------------
二、各程序的作用 / Programs
--------------------------------------------------------------------
run_all.py
  一键运行完整流程：数据审计 -> 60帧序列分析 -> 嵌套建模。
  若受限原始数据缺失，自动跳过审计与序列分析（并使用已提交的输出）。
  One-click full workflow: data audit -> 60-frame sequence analysis ->
  nested modelling. Skips the audit/sequence steps with a notice when the
  restricted raw data are absent (committed outputs are used instead).

data/audit_raw_data.py
  只读数据审计：ID/列/帧数/有限性/正光谱/均值对账/温度/参考Hb一致性。
  需要受限数据 Raw_Data/ 与 information.xlsx。输出 data/RAW_DATA_AUDIT.json。
  Read-only audit of IDs, columns, frame counts, finite values, positive
  spectra, mean reconciliation, temperature, and reference Hb. Requires the
  restricted Raw_Data/ and information.xlsx. Writes data/RAW_DATA_AUDIT.json.

analyze_60frame_sequence.py
  60帧序列质量分析：CV、首末变化、lag-1自相关、AR(1)有效帧数、稳健异常帧、
  聚合敏感性。需要受限数据 Raw_Data/。输出 outputs/sequence_quality/。
  60-frame sequence-quality analysis: CV, start-end change, lag-1
  autocorrelation, AR(1) effective frame count, robust outliers, and
  aggregation sensitivity. Requires restricted Raw_Data/. Outputs to
  outputs/sequence_quality/.

make_group_spectra.py
  生成Hb分组平均光谱图（补充材料图S1）与前1/3后1/3时段漂移统计。分组光谱仅
  需公开的 data/model_input_samples.csv，始终运行；漂移统计需受限原始数据，
  缺失时自动跳过并提示。输出 outputs/sequence_quality/。
  Generates the Hb-group mean-spectra figure (Supplementary Fig. S1) and the
  first-third vs last-third drift statistics. The group-spectra part uses only
  the public data/model_input_samples.csv and always runs; the drift part needs
  the restricted raw frames and is skipped with a notice in public mode.
  Outputs to outputs/sequence_quality/.

model_prediction.py
  核心建模：仅使用公开的 data/model_input_samples.csv。在嵌套交叉验证内层
  联合选择特征面板、模型族与超参数；外层生成OOF预测；输出全部模型结果、
  置换重要性、bootstrap与部署模型。输出 outputs/model_results/。
  Core modelling: uses only the public data/model_input_samples.csv. Jointly
  selects feature panel, model family, and hyperparameters within the inner
  cross-validation; produces OOF predictions on the outer folds; outputs all
  model results, permutation importance, bootstraps, and the deployment model
  to outputs/model_results/.

predict_hb.py
  部署推理：用 deployment_model.joblib 对含18个波长列的新CSV预测Hb。
  Deployment inference: predicts Hb for a new CSV with the 18 wavelength
  columns using deployment_model.joblib.

hb_model/features.py
  可复用的固定特征定义与 scikit-learn 特征转换器（训练与部署共用）。
  Reusable fixed feature definitions and the scikit-learn transformer used
  by both training and deployment.

hb_model/estimators.py
  可导入的维度安全 PCA / PLS 估计器（用于可序列化模型）。
  Importable dimension-safe PCA / PLS estimators for serialized models.

--------------------------------------------------------------------
三、运行顺序 / Run order
--------------------------------------------------------------------
完整流程（需受限原始数据）：
  python run_all.py
分步运行：
  python data/audit_raw_data.py
  python analyze_60frame_sequence.py
  python make_group_spectra.py
  python model_prediction.py
部署预测：
  python predict_hb.py --input path/to/new_spectra.csv
  （默认输出 outputs/predictions.csv）

说明：run_all.py 始终运行 make_group_spectra.py 的分组光谱部分（仅需公开数据）；
仅当受限原始数据存在时才计算漂移统计。公开模式下审计/序列分析/漂移统计被跳过，
并提示使用已提交的输出。

Full workflow (requires restricted raw data):
  python run_all.py
Step-by-step:
  python data/audit_raw_data.py
  python analyze_60frame_sequence.py
  python model_prediction.py
Deployment prediction:
  python predict_hb.py --input path/to/new_spectra.csv
  (default output: outputs/predictions.csv)

重要：所有脚本应在本文件夹（02_model_prediction）下运行，且已在本目录
验证通过（2026-08）。运行前请先安装 requirements.txt 中的依赖。
Run all scripts from this folder (02_model_prediction). All scripts have
been verified here (2026-08). Install the dependencies in requirements.txt
first.

--------------------------------------------------------------------
四、数据说明 / Data
--------------------------------------------------------------------
公开（PUBLIC，本文件夹内）：
  data/model_input_samples.csv   —— 130例样本级输入（ID, 18波长, Body_temp, val），
      仅凭此文件即可复现核心建模结果。
Public (in this folder):
  data/model_input_samples.csv   —— subject-level input for 130 subjects
      (ID, 18 wavelengths, Body_temp, reference Hb in val). The core modelling
      results are reproducible from this file alone.

受限（RESTRICTED，不在公开包中）：
  data/Raw_Data/       —— 130例原始60帧逐受试者光谱（按伦理申请获取）
  data/information.xlsx —— 受试者人口学信息与参考Hb
  二者已移至作者私有目录 00_restricted_data/，需要时可向作者按伦理批件申请。
  公开包已提交相应分析结果：data/RAW_DATA_AUDIT.json、outputs/sequence_quality/。
Restricted (NOT in the public package):
  data/Raw_Data/        —— 130 per-subject raw 60-frame spectra (on request)
  data/information.xlsx —— subject demographic information and reference Hb
  Both are held in the authors' private folder 00_restricted_data/ and are
  available from the authors on request under the ethics approval. The public
  package already commits the corresponding results: data/RAW_DATA_AUDIT.json
  and outputs/sequence_quality/.

数据为未校准的 AS7265x 通道响应（任意单位），未做暗/白参考校准，并非绝对反射率。
All spectral values are uncalibrated AS7265x channel responses in arbitrary
units (no dark/white-reference calibration); they are not absolute reflectance.

--------------------------------------------------------------------
五、注意事项 / Cautions
--------------------------------------------------------------------
1. 特征面板、模型族、超参数的选择**仅在内层交叉验证中进行**，外层验证折
   不参与任何选择，避免选择偏差与信息泄漏。
   Feature panel, model family, and hyperparameter selection is performed
   ONLY within the inner cross-validation; the outer validation folds never
   participate in selection (avoids selection bias / leakage).
2. 主性能 = 3次重复各自的完整OOF指标（均值±标准差）；受试者级平均OOF预测
   为次级汇总（用于回归/一致性分析）。
   Primary performance = per-repeat pooled OOF metrics (mean +/- SD);
   subject-level averaged OOF predictions are a secondary summary.
3. 训练集重代入指标（如部署模型 training RMSE）**不是泛化性能**。
   Training re-substitution metrics are NOT generalization performance.
4. 标称"光密度(OD)"的特征是未校准通道响应的对数比值，并非真实吸光度；
   18个均值归一化特征在样本内线性相关，故44维并非44个独立维度。
   Features named "optical density (OD)" are log-ratio transforms of
   uncalibrated channel responses, not true absorbance; the 18 mean-normalized
   features are linearly dependent within a sample, so the 44 dimensions are
   not 44 independent measurements.
5. Body_temp 仅为质量控制协变量，不参与预测特征。
   Body_temp is a quality-control covariate only; it is excluded from the
   prediction features.
6. 置换重要性描述预测依赖，不作因果推断。
   Permutation importance describes predictive dependence, not causality.
7. 结果基于单中心130例内部交叉验证，无外部验证；用于可行性论证。
   Results are from single-center internal cross-validation with no external
   validation; intended as feasibility evidence.

--------------------------------------------------------------------
六、输出说明 / Outputs
--------------------------------------------------------------------
outputs/model_results/     —— 模型正式输出（详见 OUTPUTS_GUIDE.txt）
outputs/sequence_quality/  —— 60帧序列质量正式输出（详见 OUTPUTS_GUIDE.txt）
outputs/predictions.csv    —— predict_hb.py 的默认输出

outputs/model_results/     —— formal model outputs (see OUTPUTS_GUIDE.txt)
outputs/sequence_quality/  —— formal sequence-quality outputs (see OUTPUTS_GUIDE.txt)
outputs/predictions.csv    —— default output of predict_hb.py

