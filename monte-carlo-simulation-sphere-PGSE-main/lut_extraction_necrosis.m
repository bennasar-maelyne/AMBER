% Two-population (alive/dead cells) necrosis LUT — extraction step.
%
% Run this after run_necrosis_cuda_simulation_V4.m (needs the
% processed_sphere_ids.txt it writes). Builds two .mat files in the
% population folder:
%   - lookup_table_two_pop.mat            main LUT block (is_sensitivity=false)
%                                          fields: params, signals_4D, sequence
%                                          (same schema as lookup_table_optim.mat,
%                                          so Acquisition_Opti/opt_engine.py can
%                                          load it the same way — params is 6D
%                                          here: [f, Dex, rmean, rsd, kappa_dead,
%                                          f_alive]; kappa_alive/swelling_factor
%                                          are fixed for this block and stored in
%                                          sequence, not as params columns, since
%                                          a constant dimension is degenerate for
%                                          Delaunay triangulation).
%   - lookup_table_two_pop_sensitivity.mat  the 3 sensitivity sub-studies
%                                          (is_sensitivity=true): kappa_alive
%                                          sweep, swelling_factor sweep,
%                                          kappa_alive at representative points
%                                          of the 5 non-necrotic phenotypes.
%                                          fields: params, signals_4D,
%                                          kappa_alive, swelling_factor,
%                                          sens_dim, sens_phenotype, sequence.
%
% Converted from LUT_extraction_necrosis.mlx (data/AMBER-main/
% lognorm_population_RealisticTests2_V3/) to a plain script, fixing 3 issues
% found in the original prototype:
%   1. Hardcoded /Users/hp024/... path (the original researcher's machine)
%      replaced by a path relative to this file.
%   2. population_label was missing the "_necrosis" suffix (pointed at the
%      wrong, non-necrosis population folder).
%   3. The original looped `for i = 1:Ncombos` with Ncombos taken from
%      params_in.txt's row COUNT, but then used i directly as the sphere
%      folder number (sprintf('sphere_%04d', i)). This only works if no
%      spheres were skipped. 192/1848 spheres here failed upstream (CPU
%      packing at f=0 -> degenerate phantom, see MANIFEST.csv
%      status=FAILED_bad_geometry) and are skipped non-contiguously, so
%      "processing order" and "sphere folder number" now diverge. This
%      script instead loops over processed_sphere_ids.txt (written by
%      run_necrosis_cuda_simulation_V4.m), which lists the real folder
%      number for every successfully processed sphere.
%   4. Added: split by is_sensitivity.txt / sensitivity_dim.txt, which the
%      original prototype (written before the 3 sensitivity sub-studies
%      existed) had no notion of — it would otherwise mix all 3 sensitivity
%      arms into the same LUT as the main block.

%% Setup
root0 = fileparts(mfilename('fullpath'));
root = fullfile(root0, 'data');
projname = 'AMBER_maelyne';
population_type = 'lognorm';
population_label = [population_type, '_population_RealisticTests2_V3_necrosis'];
projectpath = fullfile(root, projname, population_label);

lut_file      = fullfile(projectpath, 'lookup_table_two_pop.mat');
lut_sens_file = fullfile(projectpath, 'lookup_table_two_pop_sensitivity.mat');

if isfile(lut_file) && isfile(lut_sens_file)
    fprintf('Both output files already exist — nothing to do.\n');
    fprintf('Delete them first if you want to force re-extraction.\n');
    fprintf('  main LUT        : %s\n', lut_file);
    fprintf('  sensitivity LUT : %s\n', lut_sens_file);
    return
end

processed_ids_file = fullfile(projectpath, 'processed_sphere_ids.txt');
if ~exist(processed_ids_file, 'file')
    error(['processed_sphere_ids.txt not found in %s -- run ' ...
           'run_necrosis_cuda_simulation_V4.m first.'], projectpath);
end
processed_ids = readmatrix(processed_ids_file);
Ncombos = numel(processed_ids);
fprintf('%d processed spheres listed in processed_sphere_ids.txt\n', Ncombos);

%% Acquisition sequence (assumed identical across all spheres)
simdir0 = fullfile(projectpath, sprintf('sphere_%04d', processed_ids(1)));

btab_raw = readmatrix(fullfile(simdir0, 'gradient_bvalstab.txt'));
[C, IA, ~] = unique(btab_raw);
bval   = C / 1000;
n_bvec = IA(2) - IA(1);
Btab   = readmatrix(fullfile(simdir0, 'gradient_btab.txt'));
btab   = reshape(Btab, 4, []);   % gradient_btab is n_bval*n_bvec*4 values
bvecs  = btab(2:end, 1:n_bvec).';

TD           = readmatrix(fullfile(simdir0, 'TD_array.txt'));
pulse_widths = readmatrix(fullfile(simdir0, 'gradient_DELdel.txt'));
pulse_widths = reshape(pulse_widths, 2, []).';
delta        = pulse_widths(:, 2);

n_bval   = numel(bval);
n_del    = numel(TD);
n_signals = n_bvec * n_bval * n_del;

sequence.bval  = bval;
sequence.bvecs = bvecs;
sequence.n_bval = n_bval;
sequence.n_bvec = n_bvec;
sequence.n_del  = n_del;
sequence.TD     = TD;
sequence.delta  = delta(1:n_del);

fprintf('Sequence: %d b-values, %d TDs, %d directions (%d signals/sphere)\n', ...
    n_bval, n_del, n_bvec, n_signals);

%% Per-sphere extraction
params_all     = zeros(Ncombos, 6);   % f, Dex, rmean, rsd, kappa_dead, f_alive
signals_all    = zeros(Ncombos, n_del, n_bval, n_bvec);
kappa_alive_all = zeros(Ncombos, 1);
swelling_all    = zeros(Ncombos, 1);
is_sens_all     = false(Ncombos, 1);
sens_dim_all    = repmat({'none'}, Ncombos, 1);
sens_pheno_all  = repmat({'NA'}, Ncombos, 1);
valid           = false(Ncombos, 1);

for idx = 1:Ncombos
    i = processed_ids(idx);
    simname = sprintf('sphere_%04d', i);
    simdir  = fullfile(projectpath, simname);

    parafile = fullfile(simdir, 'sim_para.txt');
    if ~exist(parafile, 'file')
        warning('%s listed in processed_sphere_ids.txt but sim_para.txt is missing -- skipping.', simname);
        continue;
    end
    paravalues  = readmatrix(parafile);
    % sim_para.txt: dt, TN, NPar, Din, Dex, kappa_alive, kappa_dead, f_alive, pinit, res
    Dex         = paravalues(5);
    kappa_alive = paravalues(6);
    kappa_dead  = paravalues(7);
    f_alive     = paravalues(8);

    pop_para_file = fullfile(simdir, 'population_para.txt');
    if ~exist(pop_para_file, 'file')
        warning('%s missing population_para.txt -- skipping.', simname);
        continue;
    end
    pop_para = readmatrix(pop_para_file);
    % population_para.txt: rmean, rsd, population_perc, f, kappa_alive, kappa_dead, f_alive, swelling
    rmean    = pop_para(1);
    rsd      = pop_para(2);
    f        = pop_para(4);
    swelling = pop_para(8);

    % Les valeurs ci-dessus sont les valeurs DEMANDEES. Jusqu'en 09/2026 c'est
    % ce qui partait dans la LUT, ce qui a rendu invisible le fait que
    % l'empaquetage ne tournait pas : f etait ecrete a 0.2697 et rsd n'a jamais
    % atteint le packer. On lit donc la geometrie reellement produite. Les rayons
    % finaux sont dans phantom_rCir.txt (unites boite, cote = 1) et l'echelle
    % dans phantom_res.txt, d'ou f = sum(4/3 pi r^3), rmean/rsd = stats(r0)*res.
    % r0 ramene les cellules mortes a leur rayon avant gonflement : rmean/rsd
    % decrivent la population de la consigne (comme le catalogue), sinon rmean
    % gonfle de (swelling-1)*(1-f_alive). f, lui, porte sur les rayons reels.
    % Meme convention que Acquisition_Opti/build_lut_V5.py.
    rcir_file = fullfile(simdir, 'phantom_rCir.txt');
    res_file  = fullfile(simdir, 'phantom_res.txt');
    if exist(rcir_file, 'file') && exist(res_file, 'file')
        rc_box = readmatrix(rcir_file);
        res_um = readmatrix(res_file);
        if isfinite(res_um) && ~isempty(rc_box) && mean(rc_box) > 0
            cell_type = readmatrix(fullfile(simdir, 'phantom_cellType.txt'));
            r0    = rc_box;
            r0(cell_type == 1) = r0(cell_type == 1) / swelling;
            f     = sum(4/3*pi*rc_box.^3);
            rmean = mean(r0) * res_um;
            rsd   = std(r0)  * res_um;
            f_alive = mean(cell_type == 0);
        else
            warning('%s : geometrie degeneree -- sphere ignoree.', simname);
            continue;
        end
    else
        warning(['%s : phantom_rCir.txt/phantom_res.txt absents, repli sur les ' ...
                 'valeurs NOMINALES -- ces coordonnees ne sont pas verifiees.'], simname);
    end

    sigfile = fullfile(simdir, 'sig_diffusion.txt');
    if ~exist(sigfile, 'file')
        warning('%s missing sig_diffusion.txt -- skipping.', simname);
        continue;
    end
    sig = readmatrix(sigfile);
    if numel(sig) ~= n_signals
        warning('%s: signal length %d, expected %d -- skipping.', simname, numel(sig), n_signals);
        continue;
    end
    sig(sig < 1e-6) = 1e-3;   % guard against negative/near-zero raw counts
    sig3D = reshape(sig, [n_bvec, n_bval, n_del]);
    sig3D = permute(sig3D, [3 2 1]);   % -> [n_del, n_bval, n_bvec]

    params_all(idx, :)      = [f, Dex, rmean, rsd, kappa_dead, f_alive];
    signals_all(idx, :, :, :) = sig3D;
    kappa_alive_all(idx)    = kappa_alive;
    swelling_all(idx)       = swelling;

    is_sens_all(idx)   = strcmp(strtrim(fileread(fullfile(simdir, 'is_sensitivity.txt'))), '1');
    sens_dim_all{idx}  = strtrim(fileread(fullfile(simdir, 'sensitivity_dim.txt')));
    sens_pheno_all{idx} = strtrim(fileread(fullfile(simdir, 'phenotype_label.txt')));

    valid(idx) = true;

    if mod(idx, 200) == 0
        fprintf('Processed %d/%d spheres\n', idx, Ncombos);
    end
end

n_skipped = sum(~valid);
if n_skipped > 0
    warning('%d/%d spheres in processed_sphere_ids.txt could not be read (see warnings above).', ...
        n_skipped, Ncombos);
end

%% Split main block vs sensitivity block
main_mask = valid & ~is_sens_all;
sens_mask = valid & is_sens_all;

fprintf('\nMain block   : %d points -> %s\n', sum(main_mask), lut_file);
fprintf('Sensitivity  : %d points -> %s\n', sum(sens_mask), lut_sens_file);
for dimname = {'kappa_alive', 'swelling_factor', 'kappa_alive_phenotype'}
    n = sum(sens_mask & strcmp(sens_dim_all, dimname{1}));
    fprintf('    %-24s: %d points\n', dimname{1}, n);
end

%% Save main LUT (schema-compatible with lookup_table_optim.mat)
% save(file, '-struct', S) writes each field of S as its own top-level
% variable in the .mat file (params, signals_4D, sequence — not nested
% under "main"/"sens"), so both files load the same way as
% lookup_table_optim.mat does in Acquisition_Opti/opt_engine.py.
main = struct();
main.params     = params_all(main_mask, :);      % [f, Dex, rmean, rsd, kappa_dead, f_alive]
main.signals_4D = signals_all(main_mask, :, :, :);
main.sequence = sequence;
main.sequence.kappa_alive_fixed     = mean(kappa_alive_all(main_mask));  % should be exactly 0.01
main.sequence.swelling_factor_fixed = mean(swelling_all(main_mask));     % should be exactly 1.2

save(lut_file, '-struct', 'main', '-v7.3');
fprintf('\nSaved main LUT -> %s\n', lut_file);
fprintf('  params shape     : %s\n', mat2str(size(main.params)));
fprintf('  signals_4D shape : %s\n', mat2str(size(main.signals_4D)));
fprintf('  kappa_alive_fixed = %g (should be 0.01)\n', main.sequence.kappa_alive_fixed);
fprintf('  swelling_factor_fixed = %g (should be 1.2)\n', main.sequence.swelling_factor_fixed);

%% Save sensitivity block
sens = struct();
sens.params         = params_all(sens_mask, :);   % [f, Dex, rmean, rsd, kappa_dead, f_alive]
sens.signals_4D     = signals_all(sens_mask, :, :, :);
sens.kappa_alive     = kappa_alive_all(sens_mask);
sens.swelling_factor = swelling_all(sens_mask);
sens.sens_dim        = sens_dim_all(sens_mask);
sens.sens_phenotype  = sens_pheno_all(sens_mask);
sens.sequence        = sequence;

save(lut_sens_file, '-struct', 'sens', '-v7.3');
fprintf('\nSaved sensitivity block -> %s\n', lut_sens_file);
fprintf('  params shape     : %s\n', mat2str(size(sens.params)));
fprintf('  signals_4D shape : %s\n', mat2str(size(sens.signals_4D)));

disp('Done.');
