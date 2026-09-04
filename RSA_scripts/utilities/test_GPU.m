function find_max_gpu_matrix()
    gpuDevice();  % Make sure GPU is selected
    max_size = 1000;
    step = 500;

    while true
        try
            fprintf("🔍 Trying matrix of size %dx%d...\n", max_size, max_size);
            A = gpuArray.rand(max_size, max_size);
            B = gpuArray.rand(max_size, max_size);

            tic;
            C = A * B;
            wait(gpuDevice);  % Ensure computation finishes
            t = toc;
            fprintf("✅ Success! Time taken: %.4f s\n", t);

            max_size = max_size + step;  % Increase size
        catch ME
            fprintf("❌ Failed at size %d: %s\n", max_size, ME.message);
            break;
        end
    end

    fprintf("🚫 Max successful matrix size was: %d x %d (≈ %.2f GB used)\n", ...
        max_size - step, max_size - step, ((max_size - step)^2 * 8 * 2) / 1e9);
end