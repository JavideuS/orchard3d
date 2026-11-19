% Euclidean pdist2 for MATLAB installs without the Statistics and Machine Learning Toolbox.
% TreeQSM (tree_sets.m) only calls pdist2(A, B) with the default Euclidean distance.
% run_treeqsm.m adds this folder to the path only when the toolbox version is missing.
function D = pdist2(A, B)
D = sqrt(max(sum(A.^2, 2) + sum(B.^2, 2)' - 2 * (A * B'), 0));
end
