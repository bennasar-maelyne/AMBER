function params = get_sobol_samples_V4(projectpath,root_helper,Dex_sample,rmean_sample,rsd_sample,f_sample,kappa_dead_sample,f_alive_sample,Ncombos)
% Same as get_sobol_samples_V3, extended with f_alive as a free parameter.
% kappa_alive is fixed (not sampled here) per Paper_v4 Section 2.1 — see
% the separate kappa_alive sensitivity sub-study in
% cellsize_sphere_PGSE_geometry_generation_V4.m for the reviewer-robustness
% check on that value.
% Params order: Dex, rmean, rsd, f, kappa_dead, f_alive

    sobol_path = fullfile(projectpath,'sobol_params.txt');
    sobol_arraypath = fullfile(projectpath,'sobol_array.txt');

    if ~exist(sobol_arraypath,'file')

        disp('Sobol array file not found. Attempting to generate samples...')
        % Save as a txt file
        fileID = fopen(sobol_path,'w');
        fprintf(fileID, sprintf('%u %u\n%u %u\n%u %u\n%u %u\n%u %u\n%u %u\n%u', ...
            Dex_sample.lb, Dex_sample.ub, ...
            rmean_sample.lb, rmean_sample.ub, ...
            rsd_sample.lb, rsd_sample.ub, ...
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
        params = readmatrix(sobol_arraypath);
        % Params order is Dex, rmean, rsd, f, kappa_dead, f_alive
    end

end
