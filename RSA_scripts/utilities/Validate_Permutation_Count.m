%% Quick check: Verify permutation test actually ran 10,000 times

clear; clc;

% Load results
script_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(fileparts(script_dir));
result_dir = fullfile(repo_dir, 'RSA_Outputs', 'ResNet50-Places365', ...
    'ResNet50-Timecourse-ClusterPermutation-TimeOnly');
load(fullfile(result_dir, 'cluster_permutation_results.mat'));

% Check each condition
conditions_list = {'good_attended', 'good_distracted', 'bad_attended', 'bad_distracted'};

fprintf('=== PERMUTATION TEST VALIDATION ===\n\n');

for ci = 1:length(conditions_list)
    cond = conditions_list{ci};
    if isfield(cluster_results, cond)
        null_dist = cluster_results.(cond).null_distribution;

        fprintf('Condition: %s\n', cond);
        fprintf('  Null distribution size: %d (expected: 10000)\n', length(null_dist));
        fprintf('  Null max value: %.2f\n', max(null_dist));
        fprintf('  Null min value: %.2f\n', min(null_dist));
        fprintf('  Null mean: %.2f\n', mean(null_dist));

        % Check if all zeros (would indicate bug)
        num_zeros = sum(null_dist == 0);
        if num_zeros > length(null_dist) * 0.5
            fprintf('  ⚠️  WARNING: %.1f%% of null distribution is zero!\n', 100*num_zeros/length(null_dist));
        end
        fprintf('\n');
    end
end

fprintf('=== Check NUM_PERMUTATIONS setting ===\n');
fprintf('NUM_PERMUTATIONS in results file: %d\n', NUM_PERMUTATIONS);

fprintf('\n=== VERDICT ===\n');
if NUM_PERMUTATIONS == 10000
    fprintf('✓ NUM_PERMUTATIONS correctly set to 10000\n');
else
    fprintf('✗ NUM_PERMUTATIONS = %d (WRONG!)\n', NUM_PERMUTATIONS);
end
