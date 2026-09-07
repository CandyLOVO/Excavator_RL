%% Excavator Episode Metrics - Data Cleaning and Analysis
% 交互式 MATLAB Live Script 风格脚本
% 功能：弹窗选择产生的 Excel (.xlsx/.xls) 文件，进行完整的数据清洗、过滤、统计（成功率、置信区间、平均通行距离、平均越障时间、每段平均时长、最大/平均 roll/pitch），并保存清理后的数据和汇总。
%
% 使用方法：在 MATLAB 中打开此脚本（或复制粘贴到 Live Editor），运行各个代码段。

%% 1) 选择 Excel 文件
[filename, pathname] = uigetfile({'*.xlsx;*.xls','Excel Files (*.xlsx, *.xls)'; '*.*','All Files (*.*)'}, '选择 excavator 回合统计 Excel 文件');
if isequal(filename,0)
    disp('已取消文件选择。');
    return;
end
filepath = fullfile(pathname, filename);
fprintf('Selected file: %s\n', filepath);

%% 2) 读取表格并预览
try
    opts = detectImportOptions(filepath);
    T = readtable(filepath, opts);
catch
    warning('detectImportOptions failed, using basic readtable.');
    T = readtable(filepath);
end
nRows = height(T);
fprintf('读取行数: %d\n', nRows);

% 显示前几列名供检查
disp('表格列名 (preview):');
disp(T.Properties.VariableNames(:));

%% 3) 用户选项（最小步数、是否跳过每个 env 的首回合、是否删除全 0 行、是否保存清理结果）
prompt = {'仅分析最近 N 个有效回合（0=全部，默认 500）:', '保留的最小步数 episode\_steps（默认 10）:', '是否跳过每个 env 的首回合 ep\_in\_env==1（1=跳过，0=不跳过，默认 1）:', '最小通行距离阈值 m（小于视为近似 0，默认 0.01）:', '是否排除所有关键字段均为 0 的回合（1=删除，0=保留，默认 1）:', '是否限制每个 env 的最大样本数（0=不限制，默认 0）:', '是否保存清理后的文件（1=保存，0=不保存，默认 1）:'};
dlgtitle = '分析选项';
definput = {'500','10','1','0.01','1','0','1'};
answer = inputdlg(prompt, dlgtitle, [1 80], definput);
if isempty(answer)
    disp('已取消选项输入。');
    return;
end
N_recent = max(0, round(str2double(answer{1}))); % 0 表示全部有效回合
min_steps = max(1, round(str2double(answer{2})));
skip_first = logical(str2double(answer{3}));
min_travel_thresh = max(0, str2double(answer{4}));
aggressive_drop_zero = logical(str2double(answer{5}));
max_per_env = max(0, round(str2double(answer{6}))); % 0 表示不限制
save_clean = logical(str2double(answer{7}));

fprintf('配置: N_recent=%d, min_steps=%d, skip_first=%d, min_travel=%.4f, aggressive_drop_zero=%d, max_per_env=%d, save_clean=%d\n', ...
    N_recent, min_steps, skip_first, min_travel_thresh, aggressive_drop_zero, max_per_env, save_clean);

%% 4) 标准化并提取关键列（兼容多种列名）
origNames = T.Properties.VariableNames;
% 建立归一化名字映射（去除非字母数字并转小写）
normMap = containers.Map();
for i = 1:numel(origNames)
    key = lower(origNames{i});
    key = regexprep(key, '[^a-z0-9]', '');
    if ~isempty(key)
        normMap(key) = origNames{i};
    end
end

% 查找并提取列的辅助函数将在文件末尾定义（findVarName, toNumeric, parseStageDurations）

% 常见候选名
success = toNumericField(T, normMap, {'success', 'is_success', 'suc'}, nRows);
fallen = toNumericField(T, normMap, {'fallen', 'isfallen', 'fall', 'fell'}, nRows);
travel = toNumericField(T, normMap, {'travel_distance', 'travel', 'distance', 'tot_travel', 'traveldistance'}, nRows);
episode_steps = toNumericField(T, normMap, {'episode_steps', 'steps', 'ep_steps', 'episodesteps', 'stepcount'}, nRows);
truncated = toNumericField(T, normMap, {'truncated', 'timeout', 'time_out', 'timedout'}, nRows);
flip_reset = toNumericField(T, normMap, {'flip_reset', 'flipped', 'flipreset'}, nRows);
ep_in_env = toNumericField(T, normMap, {'ep_in_env', 'epinenv', 'epinenv', 'env_episode'}, nRows);
max_abs_roll_rad = toNumericField(T, normMap, {'max_abs_roll_rad', 'max_roll_rad', 'maxabsroll', 'max_roll'}, nRows);
max_abs_pitch_rad = toNumericField(T, normMap, {'max_abs_pitch_rad', 'max_pitch_rad', 'maxabspitch', 'max_pitch'}, nRows);
% env id 列（用于分析样本覆盖与 per-env 限制）
env_id = toNumericField(T, normMap, {'env_id','envid','env'}, nRows);

% stage durations raw
stageVarName = findVarName(normMap, {'stagedurations', 'stage_durations', 'stage_dur', 'stage_times', 'stagedur'});
if isempty(stageVarName)
    stage_raw = repmat({''}, nRows, 1);
else
    stage_raw = T.(stageVarName);
end

% 如果某些关键列完全为空，则尝试从替代列名中读取
% (已在 toNumericField 中处理)

%% 5) 解析 stage durations（假设最多 6 段）
numStages = 6;
stageMat = parseStageDurations(stage_raw, nRows, numStages);
% 6) 初步过滤与清洗（更严格）
% 统计 NaN/缺失状况
numNanSuccess = sum(isnan(success));
numNanTravel = sum(isnan(travel));
numNanRoll = sum(isnan(max_abs_roll_rad));
fprintf('缺失值概况: success NaN=%d, travel NaN=%d, roll NaN=%d\n', numNanSuccess, numNanTravel, numNanRoll);

% 基本过滤掩码
mask_skip_first = false(nRows,1);
if skip_first && ~all(isnan(ep_in_env))
    mask_skip_first = (ep_in_env == 1);
end
mask_short = false(nRows,1);
if ~all(isnan(episode_steps))
    mask_short = (episode_steps < min_steps);
end
mask_fallen = false(nRows,1);
if ~all(isnan(fallen))
    mask_fallen = (fallen == 1);
end
mask_trunc = false(nRows,1);
if ~all(isnan(truncated))
    mask_trunc = (truncated == 1);
end

% 新增：严格的“全零/占位”检测
% 定义角度阈值（rad）与舞台时长阈值
angle_eps = 1e-3; % ~0.057 deg
stage_sum_eps = min_travel_thresh; % 将阶段时长总和与最小行驶距离同一阈值

% 计算每行的阶段总和（忽略 NaN）
stage_sum = nansum(stageMat, 2);

% 将 NaN 视作 0 用于“全零”判断
trav_tmp = travel; trav_tmp(isnan(trav_tmp)) = 0;
roll_tmp = max_abs_roll_rad; roll_tmp(isnan(roll_tmp)) = 0;
pitch_tmp = max_abs_pitch_rad; pitch_tmp(isnan(pitch_tmp)) = 0;
stage_tmp = stage_sum; stage_tmp(isnan(stage_tmp)) = 0;

mask_allzero = false(nRows,1);
if aggressive_drop_zero
    % 认为为占位/无效数据的条件：
    % - 未成功、未掉落、未超时
    % - 关键度量接近 0（travel < min_travel_thresh 且 roll/pitch 小于阈值 且 stage_sum 小）
    cond_metrics_zero = (trav_tmp <= min_travel_thresh) & (abs(roll_tmp) <= angle_eps) & (abs(pitch_tmp) <= angle_eps) & (stage_tmp <= stage_sum_eps);
    cond_no_flags = ((isnan(success) | success==0) & (isnan(fallen) | fallen==0) & (isnan(truncated) | truncated==0));
    mask_allzero = cond_metrics_zero & cond_no_flags;
    % 如果步数很大且有其它有效度量，则保留
    if ~all(isnan(episode_steps))
        mask_allzero = mask_allzero & (episode_steps < max(2*min_steps, 50));
    end
end

% 合成初步保留掩码（不包含 per-env 限制和最近 N 限制）
keep_mask_base = ~(mask_skip_first | mask_short | mask_fallen | mask_trunc | mask_allzero);
num_keep_base = sum(keep_mask_base);
fprintf('初步过滤后保留回合数: %d / %d\n', num_keep_base, nRows);

% 若启用按每 env 限制样本数，先从尾部（最近）开始选择
selected_idxs = find(keep_mask_base);
if isempty(selected_idxs)
    warning('未找到满足初步过滤条件的回合');
    results = struct();
    return;
end

% 从最近记录反向遍历以便优先保留最新数据
selected_idxs = selected_idxs(:);

% 应用每-env 限制
if max_per_env > 0 && exist('env_id','var') && ~all(isnan(env_id))
    sel_rev = flipud(selected_idxs);
    keep_flag = false(numel(sel_rev),1);
    env_counts_map = containers.Map('KeyType','double','ValueType','double');
    for ii = 1:numel(sel_rev)
        ridx = sel_rev(ii);
        eid = env_id(ridx);
        if isnan(eid)
            eid = -1; % treat unknown env as separate bucket
        end
        if ~isKey(env_counts_map, eid)
            env_counts_map(eid) = 0;
        end
        if env_counts_map(eid) < max_per_env
            keep_flag(ii) = true;
            env_counts_map(eid) = env_counts_map(eid) + 1;
        end
    end
    sel_rev = sel_rev(keep_flag);
    % 恢复时间顺序（由旧到新）
    selected_idxs = flipud(sel_rev);
end

% 应用最近 N 限制（基于已经过滤后的有效集）
if N_recent > 0 && numel(selected_idxs) > N_recent
    selected_idxs = selected_idxs(end-N_recent+1:end);
end

% 最终用于统计的索引
idx = selected_idxs;
M = numel(idx);
fprintf('最终选中用于统计的回合数: %d\n', M);
keep_mask = ~(mask_skip_first | mask_short | mask_fallen | mask_trunc | mask_allzero);
num_keep = sum(keep_mask);
fprintf('过滤后保留回合数: %d / %d\n', num_keep, nRows);

%% 7) 计算核心统计量与置信区间
if isempty(idx)
    warning('没有可用于统计的回合，检查过滤条件或数据源。');
    return;
end

% 成功率及 Wilson 95% CI
valid_success = success(idx);
valid_success(isnan(valid_success)) = 0; % 将缺失视为失败（可选）
n = numel(valid_success);
p = sum(valid_success==1) / n;
z = 1.96;
center = (p + (z^2)/(2*n)) / (1 + (z^2)/n);
margin = z * sqrt( (p.*(1-p)/n) + (z^2)/(4*n^2) ) / (1 + (z^2)/n);
wilson_low = max(0, center - margin);
wilson_high = min(1, center + margin);

% 平均通行距离及 t-interval
valid_travel = travel(idx);
valid_travel = valid_travel(~isnan(valid_travel));
mu_travel = mean(valid_travel);
if isempty(valid_travel)
    mu_travel = NaN; travel_ci = [NaN, NaN];
else
    se_travel = std(valid_travel) / sqrt(numel(valid_travel));
    if numel(valid_travel) > 1
        tval = tinv(0.975, numel(valid_travel)-1);
        travel_ci = [mu_travel - tval*se_travel, mu_travel + tval*se_travel];
    else
        travel_ci = [NaN, NaN];
    end
end

% 越障时间: 使用段 2..5 的完整样本计算每回合总和（仅针对选中 idx）
obsStages = 2:5;
stage_sub = stageMat(idx, obsStages);
complete_obs_mask = ~any(isnan(stage_sub), 2);
obs_sum_complete = nansum(stage_sub(complete_obs_mask, :), 2);
if ~isempty(obs_sum_complete)
    avg_obs_time_complete = mean(obs_sum_complete);
else
    avg_obs_time_complete = NaN;
end
% 每段平均（仅基于选中 idx）
per_stage_avg = NaN(1, numStages);
for j = 1:numStages
    col = stageMat(idx, j);
    if all(isnan(col))
        per_stage_avg(j) = NaN;
    else
        per_stage_avg(j) = mean(col(~isnan(col)));
    end
end

% 最大/平均 roll & pitch（转换为度）
roll_deg_all = max_abs_roll_rad(idx) * 180 / pi;
pitch_deg_all = max_abs_pitch_rad(idx) * 180 / pi;
if all(isnan(roll_deg_all))
    global_max_roll = NaN;
    avg_episode_max_roll = NaN;
else
    global_max_roll = max(roll_deg_all(~isnan(roll_deg_all)));
    avg_episode_max_roll = mean(roll_deg_all(~isnan(roll_deg_all)));
end
if all(isnan(pitch_deg_all))
    global_max_pitch = NaN;
    avg_episode_max_pitch = NaN;
else
    global_max_pitch = max(pitch_deg_all(~isnan(pitch_deg_all)));
    avg_episode_max_pitch = mean(pitch_deg_all(~isnan(pitch_deg_all)));
end

% 生成结果结构
results = struct();
results.num_total = nRows;
results.num_valid_all = num_keep_base;
results.num_selected = M;
results.num_used = M;
results.success_rate = p;
results.wilson_ci = [wilson_low, wilson_high];
results.avg_travel = mu_travel;
results.avg_travel_ci = travel_ci;
results.avg_obstacle_time_complete = avg_obs_time_complete;
results.per_stage_avg = per_stage_avg;
results.global_max_roll_deg = global_max_roll;
results.global_max_pitch_deg = global_max_pitch;
results.avg_episode_max_roll_deg = avg_episode_max_roll;
results.avg_episode_max_pitch_deg = avg_episode_max_pitch;

% 打印摘要
fprintf('\n--- 汇总结果 ---\n');
fprintf('原始总行数: %d, 初步有效回合: %d, 最终用于统计: %d\n', results.num_total, results.num_valid_all, results.num_selected);
fprintf('成功通行率 = %.4f (Wilson 95%% CI [%.4f, %.4f])\n', results.success_rate, results.wilson_ci(1), results.wilson_ci(2));
if ~isnan(results.avg_travel)
    fprintf('平均通行距离 = %.4f m (95%% CI [%.4f, %.4f])\n', results.avg_travel, results.avg_travel_ci(1), results.avg_travel_ci(2));
else
    fprintf('平均通行距离: 无有效数据\n');
end
if ~isnan(results.avg_obstacle_time_complete)
    fprintf('平均越障完成时间(完整障碍段样本) = %.4f s\n', results.avg_obstacle_time_complete);
else
    fprintf('平均越障完成时间(完整样本) 无足够数据\n');
end
fprintf('每段平均时长 (s) = [ ');
fprintf('%.3f ', results.per_stage_avg);
fprintf(']\n');
fprintf('全局最大 roll = %.2f deg, 全局最大 pitch = %.2f deg\n', results.global_max_roll_deg, results.global_max_pitch_deg);
fprintf('回合平均最大 roll = %.2f deg, 回合平均最大 pitch = %.2f deg\n', results.avg_episode_max_roll_deg, results.avg_episode_max_pitch_deg);

%% 8) 保存清理数据与结果（可选）
if save_clean && (num_keep > 0)
    % 构造清理后的表格（原表中保留并添加一列 pass_mask）
    cleanT = T(keep_mask, :);
    % 增加原始索引
    cleanT.OriginalRow = find(keep_mask);

    % 写入同目录下的 *_clean.xlsx
    [p, nm, ext] = fileparts(filename);
    cleanFilename = fullfile(pathname, [nm '_clean.xlsx']);
    try
        writetable(cleanT, cleanFilename);
        fprintf('已保存清理后的数据到: %s\n', cleanFilename);
    catch ME
        warning('保存清理数据失败: %s', ME.message);
    end

    % 保存结果汇总为简单表格
    summaryFilename = fullfile(pathname, [nm '_summary.xlsx']);
    try
        % 将 results 转为 table 的形式
        sums = struct('num_total', results.num_total, 'num_used', results.num_used, 'success_rate', results.success_rate, ...
            'wilson_low', results.wilson_ci(1), 'wilson_high', results.wilson_ci(2), 'avg_travel', results.avg_travel, 'avg_travel_ci_low', results.avg_travel_ci(1), 'avg_travel_ci_high', results.avg_travel_ci(2), ...
            'avg_obs_time_complete', results.avg_obs_time_complete, 'global_max_roll_deg', results.global_max_roll_deg, 'global_max_pitch_deg', results.global_max_pitch_deg);
        summaryTable = struct2table(sums);
        writetable(summaryTable, summaryFilename);
        fprintf('已保存汇总到: %s\n', summaryFilename);
    catch ME
        warning('保存汇总失败: %s', ME.message);
    end
end

%% 9) 可视化（直方图和箱线图）
if M > 0
    figure('Name','Travel Distance Distribution');
    histogram(valid_travel); xlabel('travel distance (m)'); ylabel('count');
    figure('Name','Episode Max Roll (deg)');
    histogram(roll_deg_all(~isnan(roll_deg_all))); xlabel('max roll (deg)'); ylabel('count');
    figure('Name','Episode Max Pitch (deg)');
    histogram(pitch_deg_all(~isnan(pitch_deg_all))); xlabel('max pitch (deg)'); ylabel('count');
end

%% 辅助函数（定义在脚本末尾）
function varName = findVarName(normMap, candidates)
    varName = '';
    for k = 1:numel(candidates)
        key = lower(candidates{k});
        key = regexprep(key, '[^a-z0-9]', '');
        if isempty(key)
            continue;
        end
        if isKey(normMap, key)
            varName = normMap(key);
            return;
        end
    end
end

function vec = toNumericField(T, normMap, candidates, n)
    % 返回长度为 n 的 numeric 列向量（找不到则 NaN）
    varName = findVarName(normMap, candidates);
    if isempty(varName)
        vec = NaN(n,1);
        return;
    end
    col = T.(varName);
    vec = toNumeric(col, n);
end

function arr = toNumeric(colData, n)
    % 将表列（可能为数值、字符串、cell 等）转换为 n x 1 的 double，失败处为 NaN
    if isempty(colData)
        arr = nan(n,1);
        return;
    end
    try
        if isnumeric(colData)
            arr = double(colData(:));
            if numel(arr) < n
                arr = [arr; nan(n - numel(arr), 1)];
            else
                arr = arr(1:n);
            end
            return;
        elseif iscell(colData)
            arr = nan(n,1);
            for ii = 1:n
                v = colData{ii};
                if isnumeric(v)
                    arr(ii) = double(v(1));
                elseif isstring(v) || ischar(v)
                    s = string(v);
                    if strlength(s) == 0
                        arr(ii) = NaN;
                    else
                        num = str2double(s);
                        if ~isnan(num)
                            arr(ii) = num;
                        else
                            m = regexp(char(s), '[-+]?\d*\.?\d+([eE][-+]?\d+)?', 'match');
                            if ~isempty(m)
                                arr(ii) = str2double(m{1});
                            else
                                arr(ii) = NaN;
                            end
                        end
                    end
                else
                    try
                        arr(ii) = double(v);
                    catch
                        arr(ii) = NaN;
                    end
                end
            end
            return;
        elseif isstring(colData) || ischar(colData)
            sarr = string(colData);
            arr = nan(n,1);
            for ii = 1:n
                s = sarr(ii);
                if strlength(s) == 0
                    arr(ii) = NaN;
                else
                    num = str2double(s);
                    if ~isnan(num)
                        arr(ii) = num;
                    else
                        m = regexp(char(s), '[-+]?\d*\.?\d+([eE][-+]?\d+)?', 'match');
                        if ~isempty(m)
                            arr(ii) = str2double(m{1});
                        else
                            arr(ii) = NaN;
                        end
                    end
                end
            end
            return;
        else
            % fallback
            arr = nan(n,1);
            try
                tmp = double(colData(:));
                arr(1:min(n,numel(tmp))) = tmp(1:min(n,numel(tmp)));
            catch
            end
            return;
        end
    catch
        arr = nan(n,1);
    end
end

function stageMat = parseStageDurations(raw, n, nStages)
    % raw 可能为 cell / string / numeric 列，解析每行中的数字序列，返回 n x nStages 的矩阵
    stageMat = nan(n, nStages);
    if isempty(raw)
        return;
    end
    for ii = 1:n
        try
            entry = raw(ii);
            if iscell(entry)
                val = entry{1};
            else
                val = entry;
            end
            if isempty(val)
                continue;
            end
            if isnumeric(val)
                v = double(val(:))';
            elseif isstring(val) || ischar(val)
                s = char(val);
                if isempty(s)
                    continue;
                end
                m = regexp(s, '[-+]?\d*\.?\d+([eE][-+]?\d+)?', 'match');
                if isempty(m)
                    v = [];
                else
                    v = str2double(m);
                end
            else
                % 尝试字符串化后解析
                s = char(string(val));
                m = regexp(s, '[-+]?\d*\.?\d+([eE][-+]?\d+)?', 'match');
                if isempty(m)
                    v = [];
                else
                    v = str2double(m);
                end
            end
            if ~isempty(v)
                len = min(numel(v), nStages);
                stageMat(ii, 1:len) = v(1:len);
            end
        catch
            % 忽略解析错误，保持 NaN
        end
    end
end
