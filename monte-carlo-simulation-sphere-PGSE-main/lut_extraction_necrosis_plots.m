% Diagnostic plots for the necrosis LUT (lookup_table_two_pop.mat).
%
% Run this after lut_extraction_necrosis.m. Reproduces the exploratory
% plots from LUT_extraction_necrosis.mlx (data/AMBER-main/
% lognorm_population_RealisticTests2_V3/, cells 1-11), adapted to:
%   - the new 6-column params layout: [f, Dex, rmean, rsd, kappa_dead, f_alive]
%     (kappa_alive dropped as a params column — it's now a fixed scalar,
%     sequence.kappa_alive_fixed, since the main LUT block holds it constant;
%     see lut_extraction_necrosis.m for why a constant dimension can't be a
%     Delaunay triangulation axis). Old column indices: kappa_dead was 6,
%     f_alive was 7; here kappa_dead is 5, f_alive is 6.
%   - the main LUT block only (lookup_table_two_pop.mat) — this mirrors what
%     the original .mlx plotted (it predates the main/sensitivity split).
%     Sensitivity-block diagnostics belong in the dedicated Phase 2
%     sensitivity-analysis scripts, not here.
%
% Not ported: the .mlx's cell 12 (LUT1 vs LUT2 comparison against an older
% lookup_table.mat) — that file's relevance/location would need checking
% first; skipped for now. Cell 13 (single-point lookup table printout) is
% also skipped as a one-off exploratory snippet rather than a saved figure.

%% Setup
root0 = fileparts(mfilename('fullpath'));
root = fullfile(root0, 'data');
projname = 'AMBER_maelyne';
population_type = 'lognorm';
population_label = [population_type, '_population_RealisticTests2_V3_necrosis'];
projectpath = fullfile(root, projname, population_label);

lut_file = fullfile(projectpath, 'lookup_table_two_pop.mat');
if ~exist(lut_file, 'file')
    error('%s not found -- run lut_extraction_necrosis.m first.', lut_file);
end
load(lut_file, 'params', 'signals_4D', 'sequence');

FIG_DIR = fullfile(projectpath, 'Figures');
if ~exist(FIG_DIR, 'dir')
    mkdir(FIG_DIR);
end

bval  = sequence.bval;
TD    = sequence.TD;
bvecs = sequence.bvecs;

% params columns: 1=f, 2=Dex, 3=rmean, 4=rsd, 5=kappa_dead, 6=f_alive
COL_F = 1; COL_DEX = 2; COL_RMEAN = 3; COL_RSD = 4; COL_KDEAD = 5; COL_FALIVE = 6;

%% Cell 1 — Verification prints
fprintf('=== VERIFICATION ===\n');
disp('--- b values ---');       disp(bval);
disp('--- Diffusion times ---'); disp(TD);
disp('--- Gradient directions ---'); disp(bvecs);

fprintf('kappa_alive (fixed) = %g\n', sequence.kappa_alive_fixed);
fprintf('swelling_factor (fixed) = %g\n', sequence.swelling_factor_fixed);

fprintf('\n=== POPULATION PARAMETERS (first 5 entries) ===\n');
fprintf('Sim\tf_alive\tkappa_dead\n');
for i = 1:min(5, size(params, 1))
    fprintf('%d\t%.3f\t\t%.4f\n', i, params(i, COL_FALIVE), params(i, COL_KDEAD));
end

i = 1;
s = squeeze(signals_4D(i, :, :, :));   % [n_del, n_bval, n_bvec]
fprintf('\n=== SIGNAL VERIFICATION (entry 1) ===\n');
fprintf('Signal shape: [%d x %d x %d]\n', size(s, 1), size(s, 2), size(s, 3));
fprintf('b=0 signals (should be ~1): ');
fprintf('%.3f ', s(1, 1, :));
fprintf('\n');

%% Cell 2 — 3D scatter: signal vs (f, Dex)
b0_index = 1; b_index = 3; td_index = 3;

f_all   = params(:, COL_F);
Dex_all = params(:, COL_DEX);
rsd_all = params(:, COL_RSD);
f_alive_all = params(:, COL_FALIVE);

valid_idx = rsd_all < 10 & f_alive_all < 1;
f_all   = f_all(valid_idx);
Dex_all = Dex_all(valid_idx);
sig_temp = squeeze(signals_4D(valid_idx, td_index, b_index, :));
S0_temp  = squeeze(signals_4D(valid_idx, td_index, b0_index, :));
sig_avg  = mean(sig_temp, 2);
S0_avg   = mean(S0_temp, 2);
sig_norm = sig_avg ./ S0_avg;

figure;
scatter3(f_all, Dex_all, sig_norm, 50, sig_norm, 'filled');
xlabel('Cell Density');
ylabel('Extracellular diffusivity (\mum^2/ms)');
zlabel('Normalized Signal (S / S_0)');
b_value_real = bval(b_index);
TD_real = TD(td_index);
title(sprintf('Normalized signal intensity (avg. over directions)\nb = %.2f ms/\\mum^2, TD = %d ms', b_value_real, TD_real));
cb = colorbar; cb.Label.String = 'Normalized Signal (S / S_0)'; cb.Label.FontSize = 12;
view(135, 30); grid on;
saveas(gcf, fullfile(FIG_DIR, sprintf('Nec_scatter3_b%d_TD%d.png', b_value_real*100, TD_real)));

%% Cell 3 — Histogram of f_alive
rsd_all = params(:, COL_RSD);
valid_idx = rsd_all < 10;
f_alive_valid = params(valid_idx, COL_FALIVE);

figure;
histogram(f_alive_valid, 100);
xlabel('Fraction alive (f_{alive})');
ylabel('Count');
title('Distribution of f_{alive} across simulations');
grid on;
saveas(gcf, fullfile(FIG_DIR, 'Nec_distribution_f_alive.png'));

%% Cell 4 — Signal decay vs b-value, per TD
rsd_all = params(:, COL_RSD);
valid_idx = rsd_all < 10;
signals_valid = signals_4D(valid_idx, :, :, :);

signals_avg_bvec = squeeze(mean(signals_valid, 4));   % [N, n_del, n_bval]
signals_mean = squeeze(mean(signals_avg_bvec, 1));     % [n_del, n_bval]
signals_std  = squeeze(std(signals_avg_bvec, 0, 1));

S0 = signals_mean(:, 1);
signals_mean_norm = signals_mean ./ S0;
signals_std_norm  = signals_std ./ S0;

figure; hold on;
my_colors = [0 0.45 0.8; 0 0.6 0.2; 1.0 0.85 0.1];
n_colors = size(my_colors, 1);
for i = 1:numel(TD)
    c = my_colors(mod(i-1, n_colors) + 1, :);
    errorbar(bval, signals_mean_norm(i, :), signals_std_norm(i, :), ...
        '-o', 'Color', c, 'DisplayName', sprintf('TD = %.0f ms', TD(i)));
end
xlabel('b-value (ms/\mum^2)');
ylabel('Normalized Signal (S/S_0)');
title('Normalized Signal vs. b-value for different Diffusion Times (TD)');
legend('Location', 'northeast'); grid on;
saveas(gcf, fullfile(FIG_DIR, 'Nec_sig_exp_decay.png'));

%% Cell 5 — 3D scatter colored by f_alive bins
b0_index = 1; b_index = 7; td_index = 3;
f_all   = params(:, COL_F);
Dex_all = params(:, COL_DEX);
rsd_all = params(:, COL_RSD);
f_alive_all = params(:, COL_FALIVE);

valid_idx = rsd_all < 10 & f_alive_all < 1;
f_all   = f_all(valid_idx);
Dex_all = Dex_all(valid_idx);
f_alive_all = f_alive_all(valid_idx);
sig_temp = squeeze(signals_4D(valid_idx, td_index, b_index, :));
S0_temp  = squeeze(signals_4D(valid_idx, td_index, b0_index, :));
sig_avg  = mean(sig_temp, 2);
S0_avg   = mean(S0_temp, 2);
sig_norm = sig_avg ./ S0_avg;

num_bins = 3;
edges = linspace(min(f_alive_all), max(f_alive_all), num_bins + 1);
bin_ids = discretize(f_alive_all, edges);

figure;
scatter3(f_all, Dex_all, sig_norm, 50, bin_ids, 'filled');
xlabel('Cell Density');
ylabel('Extracellular diffusivity (\mum^2/ms)');
zlabel('Normalized Signal (S / S_0)');
b_value_real = bval(b_index); TD_real = TD(td_index);
title(sprintf('Normalized signal intensity colored by f_{alive} bins\nb = %.2f ms/\\mum^2, TD = %d ms', b_value_real, TD_real));
cb = colorbar; cb.Label.String = 'f_{alive} bin index';
cb.Ticks = 1:num_bins;
cb.TickLabels = arrayfun(@(i) sprintf('[%.2f, %.2f]', edges(i), edges(i+1)), 1:num_bins, 'UniformOutput', false);
cb.Label.FontSize = 12;
view(135, 30); grid on;
saveas(gcf, fullfile(FIG_DIR, sprintf('Nec_scatter_bin_b%d_TD%d.png', b_value_real*100, TD_real)));

%% Cell 6 — Signal vs f_alive for 10 (b, TD) pairs, with linear trend
b_values  = 1:min(10, numel(bval));
td_values = repmat(3, 1, numel(b_values));
num_bins  = 10;

figure('Position', [100, 100, 1500, 1500]);
for k = 1:numel(b_values)
    b_index  = b_values(k);
    td_index = td_values(k);

    rsd_all = params(:, COL_RSD);
    valid_idx = rsd_all < 10 & params(:, COL_FALIVE) < 1;
    f_alive_k = params(valid_idx, COL_FALIVE);

    sig_temp = squeeze(signals_4D(valid_idx, td_index, b_index, :));
    sig_avg  = mean(sig_temp, 2);
    S0_temp  = squeeze(signals_4D(valid_idx, td_index, 1, :));
    S0_avg   = mean(S0_temp, 2);
    sig_norm = sig_avg ./ S0_avg;

    edges = linspace(min(f_alive_k), max(f_alive_k), num_bins + 1);
    bin_ids = discretize(f_alive_k, edges);
    bin_centers = 0.5 * (edges(1:end-1) + edges(2:end));
    mean_sig = accumarray(bin_ids, sig_norm, [num_bins, 1], @mean, NaN);

    subplot(5, 2, k);
    scatter(f_alive_k, sig_norm, 20, 'filled'); hold on;
    plot(bin_centers, mean_sig, '-o', 'Color', 'r', 'LineWidth', 2, 'MarkerFaceColor', 'r');

    ok_bins = ~isnan(mean_sig);
    if sum(ok_bins) >= 2
        coeffs = polyfit(bin_centers(ok_bins), mean_sig(ok_bins), 1);
        slope = coeffs(1);
        y_fit = polyval(coeffs, bin_centers(ok_bins));
        plot(bin_centers(ok_bins), y_fit, '--k', 'LineWidth', 1.5);
    else
        slope = NaN;
    end

    xlabel('Fraction alive (f_{alive})');
    ylabel('Signal Intensity');
    title(sprintf('b=%d, TD=%d, slope=%.3f', b_index, td_index, slope));
    grid on;
end
sgtitle('Signal Intensity vs. f_{alive} for different (b, TD) pairs');
saveas(gcf, fullfile(FIG_DIR, 'Nec_signal_vs_f_alive_grid.png'));

%% Cell 7 — Signal vs kappa_dead, colored by f and Dex
b0_index = 1; b_index = 5; td_index = 3;
params_to_color = {'f', 'Dex'};
param_values = [params(:, COL_F), params(:, COL_DEX)];

valid_idx = params(:, COL_RSD) < 10;
kappa_dead_all = params(valid_idx, COL_KDEAD);
sig_temp = squeeze(signals_4D(valid_idx, td_index, b_index, :));
S0_temp  = squeeze(signals_4D(valid_idx, td_index, b0_index, :));
sig_avg  = mean(sig_temp, 2);
S0_avg   = mean(S0_temp, 2);
sig_norm = sig_avg ./ S0_avg;

figure('Position', [100, 100, 1000, 500]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for i = 1:numel(params_to_color)
    nexttile;
    values = param_values(valid_idx, i);
    scatter(kappa_dead_all, sig_norm, 40, values, 'filled');
    xlabel('\kappa_{dead} (\mum/ms)');
    ylabel('Normalized signal intensity (S/S_0)');
    title(params_to_color{i});
    grid on;
    cb = colorbar; cb.Label.String = params_to_color{i};
end
sgtitle('Normalized signal vs \kappa_{dead}, color-coded by f and Dex', 'FontSize', 16);
saveas(gcf, fullfile(FIG_DIR, 'Nec_scatter_bin_kappa.png'));

%% Cell 8 — 3D scatter: signal vs (kappa_dead, f_alive)
b0_index = 1; b_index = 7; td_index = 3;
valid_idx = params(:, COL_RSD) < 10 & params(:, COL_FALIVE) < 1.2;
f_alive_all    = params(valid_idx, COL_FALIVE);
kappa_dead_all = params(valid_idx, COL_KDEAD);
sig_temp = squeeze(signals_4D(valid_idx, td_index, b_index, :));
sig_avg  = mean(sig_temp, 2);

figure;
scatter3(kappa_dead_all, f_alive_all, sig_avg, 50, sig_avg, 'filled');
xlabel('\kappa_{dead} (permeability of dead cells)');
ylabel('Fraction alive (f_{alive})');
zlabel('Signal Intensity');
title(sprintf('Signal Intensity vs kappa_{dead} and f_{alive}\nb-index = %d, TD index = %d', b_index, td_index));
cb = colorbar; cb.Label.String = 'Signal Intensity'; cb.Label.FontSize = 12;
view(135, 30); grid on;
saveas(gcf, fullfile(FIG_DIR, 'Nec_scatter3_kappa_falive.png'));

%% Cells 9-11 — Signal vs kappa_dead, binned regression by Dex / f / f_alive
b_index = 7; td_index = 3; num_bins = 3; max_points = 1024;

bin_specs = {
    struct('name', 'Dex',     'col', COL_DEX)
    struct('name', 'f',       'col', COL_F)
    struct('name', 'f_alive', 'col', COL_FALIVE)
};

for spec_i = 1:numel(bin_specs)
    spec = bin_specs{spec_i};
    valid_idx = params(:, COL_RSD) < 10;
    valid_idx = find(valid_idx);
    if numel(valid_idx) > max_points
        valid_idx = valid_idx(1:max_points);
    end

    kappa_dead = params(valid_idx, COL_KDEAD);
    bin_var    = params(valid_idx, spec.col);
    sig_temp = squeeze(signals_4D(valid_idx, td_index, b_index, :));
    sig_avg  = mean(sig_temp, 2);

    edges = linspace(min(bin_var), max(bin_var), num_bins + 1);

    figure; hold on;
    colors = lines(num_bins);
    legend_entries = strings(num_bins, 1);
    for b = 1:num_bins
        if b < num_bins
            bin_mask = bin_var >= edges(b) & bin_var < edges(b+1);
        else
            bin_mask = bin_var >= edges(b) & bin_var <= edges(b+1);
        end
        kappa_bin = kappa_dead(bin_mask);
        sig_bin   = sig_avg(bin_mask);
        scatter(kappa_bin, sig_bin, 30, 'filled', 'MarkerFaceColor', colors(b, :));
        if numel(kappa_bin) >= 2
            coeffs = polyfit(kappa_bin, sig_bin, 1);
            slope = coeffs(1);
            k_fit = linspace(min(kappa_bin), max(kappa_bin), 100);
            sig_fit = polyval(coeffs, k_fit);
            plot(k_fit, sig_fit, '-', 'Color', colors(b, :), 'LineWidth', 2);
            legend_entries(b) = sprintf('%s bin %d (slope=%.3f)', spec.name, b, slope);
        else
            legend_entries(b) = sprintf('%s bin %d (n<2)', spec.name, b);
        end
    end
    xlabel('\kappa_{dead}');
    ylabel('Signal Intensity');
    title(sprintf('Signal intensity vs kappa_{dead} (linear regression for %d %s bins)', num_bins, spec.name));
    grid on; legend(legend_entries);
    saveas(gcf, fullfile(FIG_DIR, sprintf('Nec_kappa_dead_vs_signal_by_%s.png', spec.name)));
end

fprintf('\nAll figures saved -> %s\n', FIG_DIR);
