% Run TreeQSM on every work/treeqsm/<tree>/points.txt and save the optimum model as CSV.
%
%   matlab -batch "addpath('tools/treeqsm'); run_treeqsm('work/treeqsm', '../external/TreeQSM/src', 2)"
%
% For each tree: TreeQSM's own define_input estimates 2 x 2 x 2 patch-size values from the
% cloud; every combination is run NREP times (the cover is random); select_optimum keeps the
% model with the smallest mean point-to-cylinder distance ('all_mean_dis', TreeQSM's default).
% Writes, next to points.txt:
%   treeqsm_cylinders.csv   one row per cylinder of the optimum model
%   treeqsm_branches.csv    one row per branch
%   treeqsm_treedata.csv    TreeQSM's tree attributes (name,value)
%   treeqsm_runs.csv        attributes of every run, for the run-to-run spread
%   treeqsm_inputs.txt      the parameters of the chosen model
function run_treeqsm(work_dir, treeqsm_src, nrep)
if nargin < 3, nrep = 3; end
addpath(genpath(treeqsm_src));
if ~license('test', 'Statistics_Toolbox') || isempty(which('pdist2'))
  addpath(fullfile(fileparts(mfilename('fullpath')), 'shims'));  % Euclidean pdist2 only
end
trees = dir(fullfile(work_dir, '*', 'points.txt'));
for k = 1:numel(trees)
  d = trees(k).folder;
  [~, name] = fileparts(d);
  fprintf('== %s\n', name);
  P = load(fullfile(d, 'points.txt'));
  inputs = define_input(P, 2, 2, 2);
  inputs.name = name; inputs.tree = 1; inputs.model = 1;
  inputs.plot = 0; inputs.savemat = 0; inputs.savetxt = 0; inputs.disp = 1;
  QSMs = [];
  for r = 1:nrep
    inputs.model = r;
    Q = treeqsm(P, inputs);
    QSMs = [QSMs Q]; %#ok<AGROW>
  end
  % runs that failed have an empty cylinder table
  ok = arrayfun(@(q) isfield(q, 'cylinder') && ~isempty(q.cylinder.radius), QSMs);
  QSMs = QSMs(ok);
  write_runs(fullfile(d, 'treeqsm_runs.csv'), QSMs);
  [~, ~, ~, Opt] = select_optimum(QSMs, 'all_mean_dis');
  write_model(d, Opt);
end
end

function write_model(d, Q)
c = Q.cylinder;
T = table(c.start(:,1), c.start(:,2), c.start(:,3), c.axis(:,1), c.axis(:,2), c.axis(:,3), ...
  c.length, c.radius, c.UnmodRadius, c.parent, c.extension, c.added, c.branch, ...
  c.BranchOrder, c.PositionInBranch, c.mad, c.SurfCov, ...
  'VariableNames', {'sx','sy','sz','ax','ay','az','length_m','radius_m','unmod_radius_m', ...
  'parent','extension','added','branch','order','pos_in_branch','mad','surf_cov'});
writetable(T, fullfile(d, 'treeqsm_cylinders.csv'));
b = Q.branch;
B = table(b.order, b.parent, b.diameter, b.volume, b.length, b.angle, b.height, b.azimuth, b.zenith, ...
  'VariableNames', {'order','parent','diameter_m','volume_l','length_m','angle_deg','height_m', ...
  'azimuth_deg','zenith_deg'});
writetable(B, fullfile(d, 'treeqsm_branches.csv'));
td = Q.treedata; names = fieldnames(td); vals = {};
keep = {};
for i = 1:numel(names)
  v = td.(names{i});
  if isnumeric(v) && isscalar(v), keep{end+1} = names{i}; vals{end+1} = v; end %#ok<AGROW>
end
writetable(table(keep', cell2mat(vals)', 'VariableNames', {'name','value'}), ...
  fullfile(d, 'treeqsm_treedata.csv'));
in = Q.rundata.inputs;
fid = fopen(fullfile(d, 'treeqsm_inputs.txt'), 'w');
fprintf(fid, 'PatchDiam1 %.4f\nPatchDiam2Min %.4f\nPatchDiam2Max %.4f\nBallRad1 %.4f\nBallRad2 %.4f\n', ...
  in.PatchDiam1, in.PatchDiam2Min, in.PatchDiam2Max, in.BallRad1, in.BallRad2);
fclose(fid);
end

function write_runs(f, QSMs)
fields = {'TotalVolume','TrunkVolume','BranchVolume','TreeHeight','TrunkLength', ...
  'BranchLength','TotalLength','NumberBranches','MaxBranchOrder','DBHqsm','DBHcyl'};
fid = fopen(f, 'w');
fprintf(fid, 'PatchDiam1,PatchDiam2Min,PatchDiam2Max,model,%s\n', strjoin(fields, ','));
for q = QSMs
  in = q.rundata.inputs;
  fprintf(fid, '%.4f,%.4f,%.4f,%d', in.PatchDiam1, in.PatchDiam2Min, in.PatchDiam2Max, in.model);
  for i = 1:numel(fields)
    if isfield(q.treedata, fields{i}), fprintf(fid, ',%.5g', q.treedata.(fields{i}));
    else, fprintf(fid, ','); end
  end
  fprintf(fid, '\n');
end
fclose(fid);
end
