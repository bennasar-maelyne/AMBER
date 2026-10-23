function params = get_sobol_samples_V4(projectpath,root_helper,Dex_sample,rmean_sample,cv_sample,f_sample,kappa_dead_sample,f_alive_sample,Ncombos)
% Same as get_sobol_samples_V3, extended with f_alive as a free parameter.
% kappa_alive is fixed (not sampled here) per Paper_v4 Section 2.1 — see
% the separate kappa_alive sensitivity sub-study in
% cellsize_sphere_PGSE_geometry_generation_V4.m for the reviewer-robustness
% check on that value.
% Params order: Dex, rmean, cv, f, kappa_dead, f_alive
% The third axis is the RATIO cv = rsd/rmean, converted to rsd in um by the
% caller. Sampling rsd directly clamped 27% of the design (see
% Paper-revision/spec_generation_LUT.md).

    sobol_path = fullfile(projectpath,'sobol_params.txt');
    sobol_arraypath = fullfile(projectpath,'sobol_array.txt');

    if ~exist(sobol_arraypath,'file')

        disp('Sobol array file not found. Attempting to generate samples...')
        % Save as a txt file
        fileID = fopen(sobol_path,'w');
        fprintf(fileID, sprintf('%u %u\n%u %u\n%u %u\n%u %u\n%u %u\n%u %u\n%u', ...
            Dex_sample.lb, Dex_sample.ub, ...
            rmean_sample.lb, rmean_sample.ub, ...
            cv_sample.lb, cv_sample.ub, ...
            f_sample.lb, f_sample.ub, ...
            kappa_dead_sample.lb, kappa_dead_sample.ub, ...
            f_alive_sample.lb, f_alive_sample.ub, ...
            Ncombos));
        fclose(fileID);

        % Run script for generating Sobol samples
        disp('Please copy and paste the following commands in the terminal:')
        disp('module load python/3.9.4')
        disp(['cd ' root_helper])
        disp(['python3 create_sobol_array.py ' sobol_path])
        input('Press enter when finished:')
        try
            params = readmatrix(sobol_arraypath);
            disp('Sobol params successfully loaded.')
        catch
            disp('Sobol params not loaded!');
        end

    else
        disp('Sobol file found. Loading in array...')
        % A sobol_array.txt left over from an earlier campaign has different
        % bounds and a different number of rows, but nothing here used to check:
        % it would simply be reused, and the whole LUT would be built on the old
        % design. Same failure mode as the stale write.dat in packsph. Verify
        % against the bounds actually requested, and refuse if they disagree.
        expected = [Dex_sample.lb, Dex_sample.ub; ...
                    rmean_sample.lb, rmean_sample.ub; ...
                    cv_sample.lb, cv_sample.ub; ...
                    f_sample.lb, f_sample.ub; ...
                    kappa_dead_sample.lb, kappa_dead_sample.ub; ...
                    f_alive_sample.lb, f_alive_sample.ub];
        if ~exist(sobol_path, 'file')
            error('sobol:noParams', ...
                ['%s existe mais %s est absent : impossible de verifier que ce ' ...
                 'tirage correspond aux bornes demandees. Supprimer les deux et ' ...
                 'regenerer.'], sobol_arraypath, sobol_path);
        end
        stored = readmatrix(sobol_path);
        ok = numel(stored) >= 13 && ...
             isequal(size(stored(1:6,1:2)), size(expected)) && ...
             all(abs(stored(1:6,1:2) - expected) < 1e-9, 'all') && ...
             abs(stored(7,1) - Ncombos) < 0.5;
        if ~ok
            error('sobol:staleArray', ...
                ['%s a ete genere pour d''autres bornes ou un autre Ncombos. ' ...
                 'Supprimer sobol_array.txt et sobol_params.txt, puis relancer.'], ...
                sobol_arraypath);
        end
        params = readmatrix(sobol_arraypath);
        % Params order is Dex, rmean, cv (-> converted to rsd by the caller),
        % f, kappa_dead, f_alive
    end

end
