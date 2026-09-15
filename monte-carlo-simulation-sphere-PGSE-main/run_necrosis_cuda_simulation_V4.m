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

streamline = 1;
bval = [0, 0.25, 0.5, 0.7, 0.8, 1.0, 1.2, 1.6, 2.0, 3.5];
bvec = [1 0 1; -1 0 1; 0 1 1; 0 1 -1; 1 1 0; -1 1 0]./sqrt(2);

% Number of sphere_XXXX folders actually present (rather than a hardcoded count)
sphere_dirs = dir(fullfile(projectpath, 'sphere_*'));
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

for i = 1:Ncombos
    current_target = fullfile(root,projname,population_label,sprintf('sphere_%04u',i));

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

%% Save aggregated outputs
writematrix(Dtot, fullfile(test_data,'Dcoeff_list_all.txt'));
writematrix(params(1:size(Dtot,2),:), fullfile(test_data,'params_in.txt'));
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
