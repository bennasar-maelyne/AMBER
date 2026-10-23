% Two-population (alive/dead cells) necrosis LUT — GPU simulation step.
%
% Run this on a machine with an NVIDIA GPU + CUDA toolchain, after copying
% over the AMBER_maelyne/<population_label>/sphere_XXXX folders produced by
% cellsize_sphere_PGSE_geometry_generation_V4.m (same relative folder
% structure under monte-carlo-simulation-sphere-PGSE-main/data/).
%
% Derived from cell 5 of cellsize_sphere_PGSE_with_dictionary_creation_V3.mlx,
% with hardcoded /Users/hp024/... paths replaced by paths relative to this
% file, and Ncombos read from the actual number of sphere_XXXX folders
% instead of a hardcoded 1034.
%
% Output: population_summary.csv, params_in.txt, Dcoeff_list_all.txt, etc.
% in the population folder, plus per-sphere sig_diravg.txt files — these
% are what LUT_extraction_necrosis (in data/AMBER-main/lognorm_population_RealisticTests2_V3/)
% reads to assemble lookup_table_two_pop.mat. Update the projectpath there
% to point at population_label below before running the extraction.

%% Setup
clear
restoredefaultpath
root0 = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(root0,'lib')));
root = fullfile(root0,'data');
projname = 'AMBER_maelyne';
population_type = 'lognorm';
population_label = [population_type,'_population_RealisticTests2_V3_necrosis'];
projectpath = fullfile(root,projname,population_label);

bval = [0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];

% Number of sphere_XXXX folders actually present (rather than a hardcoded count).
% Filter to directories only: this folder also holds stray files whose name
% starts with "sphere_" (e.g. sphere_before_nec.zip), which a plain
% "sphere_*" glob would otherwise miscount as an extra combo.
sphere_dirs = dir(fullfile(projectpath, 'sphere_*'));
sphere_dirs = sphere_dirs([sphere_dirs.isdir]);
Ncombos = numel(sphere_dirs);
if Ncombos == 0
    error('No sphere_XXXX folders found in %s — did you copy over the output of cellsize_sphere_PGSE_geometry_generation_V4.m?', projectpath);
end
fprintf('Found %d sphere folders in %s\n', Ncombos, projectpath);

%% Arrays to store results across all geometries
Dtot = []; Ktot = []; dtot = []; ftot = []; TDtot = [];
f_alivetot = []; k_alivetot = []; k_deadtot = [];
n_alivetot = []; n_deadtot = []; percent_alivetot = []; percent_deadtot = [];
NParICS_alive_tot = []; NParICS_dead_tot = [];
Ditot = []; Detot = []; tptot = [];

test_data = projectpath;
cd(test_data);

sig_diravg_all = [];
params = zeros(Ncombos, 10); % dt,TN,NPar,Din,Dex,kappa_alive,kappa_dead,f_alive,initFlag,res
processed_idx = [];   % sphere indices actually processed (skips leave gaps in i)
skipped_idx   = [];   % sphere indices skipped (no simulation output)

for i = 1:Ncombos
    current_target = fullfile(root,projname,population_label,sprintf('sphere_%04u',i));

    % Some spheres failed CPU packing upstream at f=0 (empty phantom: zero
    % cells to place -> degenerate rCir/res, refused before GPU dispatch;
    % see MANIFEST.csv status=FAILED_bad_geometry and each sphere's own
    % rerun_patched.log) and never produced sim_para.txt/sig_diffusion.txt.
    % Skip them instead of erroring — f=0 is a trivial/degenerate corner
    % (empty voxel, S/S0=1 by construction) already excluded from
    % lookup_table_optim.mat's own coverage (f in [0.001, 1.0]).
    if ~exist(fullfile(current_target, 'sim_para.txt'), 'file')
        skipped_idx = [skipped_idx, i]; %#ok<AGROW>
        continue;
    end
    processed_idx = [processed_idx, i]; %#ok<AGROW>

    param_i = load(fullfile(current_target, 'sim_para.txt'));
    params(i,:) = param_i(:)';

    rms = simul3Dsphere_cuda_pgse_bvec_necrosis(current_target);

    sigi = rms.sig;
    bvali = rms.bval;

    stats = rms.getPopulationStats();
    f_alivetot = cat(1, f_alivetot, rms.f_alive);
    k_alivetot = cat(1, k_alivetot, rms.kappa_alive);
    k_deadtot  = cat(1, k_deadtot, rms.kappa_dead);

    if ~isempty(stats.n_alive)
        n_alivetot = cat(1, n_alivetot, stats.n_alive);
        n_deadtot = cat(1, n_deadtot, stats.n_dead);
        percent_alivetot = cat(1, percent_alivetot, stats.percent_alive);
        percent_deadtot = cat(1, percent_deadtot, stats.percent_dead);
    else
        n_alivetot = cat(1, n_alivetot, NaN);
        n_deadtot = cat(1, n_deadtot, NaN);
        percent_alivetot = cat(1, percent_alivetot, NaN);
        percent_deadtot = cat(1, percent_deadtot, NaN);
    end

    NParICS_alive_tot = cat(2, NParICS_alive_tot, rms.NParICS_alive);
    NParICS_dead_tot = cat(2, NParICS_dead_tot, rms.NParICS_dead);

    Di = zeros(rms.NDel,1);
    Ki = zeros(rms.NDel,1);
    sig_diravg = zeros(rms.NDel,length(bval));

    for k = 1:rms.NDel
        sigj = sigi(:,k);
        [C, IA, IC] = unique(bvali);
        sigk = zeros(numel(C),1);
        for l = 1:numel(C)
            Ik = IC==l;
            sigk(l) = mean(sigj(Ik));
        end
        sig_diravg(k,:) = sigk;

        Ineg = find(sigk<0);
        if ~isempty(Ineg)
            fprintf('Negative signal value found for sphere %u at bvalue %u.\n',i,bval(Ineg)*1000);
            fprintf('Excluding from calculation of Deff.\n');
            C = C(1:Ineg-1);
            sigk = sigk(1:Ineg-1);
        end
        A = [-C, 1/6*C.^2, C.^(3:5)];
        X = A\log(sigk(:));
        Di(k) = X(1);
        Ki(k) = X(2)/X(1)^2;
    end

    Dtot = cat(2,Dtot,Di);
    Ktot = cat(2,Ktot,Ki);
    TDtot = cat(2,TDtot,rms.Del);
    [~,I] = max(Ki);
    tptot = cat(1, tptot, rms.Del(I));

    nm = fullfile(current_target,"sig_diravg.txt");
    writematrix(sig_diravg,nm);
    sig_diravg_all = cat(3,sig_diravg_all,sig_diravg);
    nm = fullfile(current_target,"Dcoeff_list.txt");
    writematrix(Di,nm);

    nm = fullfile(current_target,"NParICS_alive_evolution.txt");
    writematrix(rms.NParICS_alive,nm);
    nm = fullfile(current_target,"NParICS_dead_evolution.txt");
    writematrix(rms.NParICS_dead,nm);

    ri = load(fullfile(current_target,'phantom_rCir.txt'));
    vi = load(fullfile(current_target,'phantom_res.txt'));
    dtot = cat(1, dtot, mean(ri)*vi*2);
    ftot = cat(1, ftot, sum(4/3*pi*ri.^3));

    Ditot = cat(1, Ditot, rms.Din);
    Detot = cat(1, Detot, rms.Dex);

    if mod(i, 50) == 0
        fprintf('Processed %d/%d simulations\n', i, Ncombos);
    end
end

if ~isempty(skipped_idx)
    fprintf('\n[WARNING] Skipped %d/%d spheres with no simulation output ', ...
        numel(skipped_idx), Ncombos);
    fprintf('(failed upstream geometry at f=0, see MANIFEST.csv).\n');
    writematrix(skipped_idx(:), fullfile(test_data,'skipped_spheres.txt'));
end

% Row k of params_in.txt / Dcoeff_list_all.txt / TD_all.txt / f_alive_all.txt
% / etc. below corresponds to original sphere processed_idx(k), NOT to
% sphere_%04u with i=k (processing order != sphere numbering once spheres
% are skipped). Save this mapping explicitly so downstream consumers (the
% Python LUT extraction script, or a manual audit) don't have to re-derive
% it from Ncombos/skipped_idx.
writematrix(processed_idx(:), fullfile(test_data,'processed_sphere_ids.txt'));

%% Save aggregated outputs
% Index params by processed_idx (not 1:size(Dtot,2)): skipped spheres leave
% gaps in the sphere index i, while Dtot/f_alivetot/etc. are appended
% contiguously in processing order, so processed_idx is what keeps rows of
% params aligned with the corresponding columns of Dtot and the other
% per-sphere outputs below.
writematrix(Dtot, fullfile(test_data,'Dcoeff_list_all.txt'));
writematrix(params(processed_idx,:), fullfile(test_data,'params_in.txt'));
writematrix(TDtot, fullfile(test_data,'TD_all.txt'));
writematrix(f_alivetot, fullfile(test_data,'f_alive_all.txt'));
writematrix(k_alivetot, fullfile(test_data,'kappa_alive_all.txt'));
writematrix(k_deadtot, fullfile(test_data,'kappa_dead_all.txt'));
writematrix(n_alivetot, fullfile(test_data,'n_alive_all.txt'));
writematrix(n_deadtot, fullfile(test_data,'n_dead_all.txt'));
writematrix(percent_alivetot, fullfile(test_data,'percent_alive_all.txt'));
writematrix(percent_deadtot, fullfile(test_data,'percent_dead_all.txt'));
writematrix(NParICS_alive_tot, fullfile(test_data,'NParICS_alive_all.txt'));
writematrix(NParICS_dead_tot, fullfile(test_data,'NParICS_dead_all.txt'));

population_summary = table(f_alivetot, k_alivetot, k_deadtot, n_alivetot, n_deadtot, ...
                          percent_alivetot, percent_deadtot, ...
                          'VariableNames', {'f_alive', 'kappa_alive', 'kappa_dead', ...
                          'n_alive', 'n_dead', 'percent_alive', 'percent_dead'});
writetable(population_summary, fullfile(test_data,'population_summary.csv'));

disp('Simulations finished and files successfully saved!');
fprintf('Population data saved for %d geometries\n', length(f_alivetot));
fprintf('Average alive cell fraction: %.2f +/- %.2f\n', mean(f_alivetot), std(f_alivetot));
fprintf('Average alive cell percentage: %.1f%% +/- %.1f%%\n', mean(percent_alivetot, 'omitnan'), std(percent_alivetot, 'omitnan'));
disp(['Next: point LUT_extraction_necrosis at ' projectpath ' and run it to build lookup_table_two_pop.mat']);
