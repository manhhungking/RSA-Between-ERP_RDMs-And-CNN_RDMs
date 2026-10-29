% Read-only inventory of all CNN convolutional RDMs and their RSM sources.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
summer=fileparts(fileparts(fileparts(fileparts(repo))));
root=fullfile(summer,'Stimulus','scenes','placenet365-fine-tuned-RSA');
models={'AlexNet-Places365','AlexNet-ImageNet', ...
    'ResNet18-Places365','ResNet18-ImageNet', ...
    'ResNet50-Places365','ResNet50-ImageNet'};
expected=[5 5 17 17 49 49];
for m=1:numel(models)
    folder=fullfile(root,'RDM_files',models{m});
    if startsWith(models{m},'AlexNet')
        layer_names={'features_0','features_3','features_6','features_8','features_10'};
    else
        files=dir(fullfile(folder,'*.mat'));
        layer_names=erase({files.name},'.mat');
        layer_names=layer_names(~strcmp(layer_names,'fc'));
    end
    assert(numel(layer_names)==expected(m));
    max_asym=0; max_diag=0; max_rsm_error=0; nonfinite=0;
    for k=1:numel(layer_names)
        filename=[layer_names{k} '.mat'];
        s=load(fullfile(folder,filename)); vars=fieldnames(s);
        assert(numel(vars)==1, 'Unexpected variables in %s',filename);
        x=double(s.(vars{1})); assert(isequal(size(x),[720 720]));
        max_asym=max(max_asym,max(abs(x-x'),[],'all'));
        max_diag=max(max_diag,max(abs(diag(x))));
        nonfinite=nonfinite+nnz(~isfinite(x));
        rsm_path=fullfile(root,'RSM_files',models{m},filename);
        if isfile(rsm_path)
            z=load(rsm_path); v=fieldnames(z); y=double(z.(v{1}));
            assert(isequal(size(y),[720 720]));
            max_rsm_error=max(max_rsm_error,max(abs(x-(1-y)),[],'all'));
        else
            max_rsm_error=NaN;
        end
    end
    cache_name=strrep(models{m},'-','_');
    cache_file=fullfile(repo,'RSA_Outputs','cache', ...
        ['RSA_timecourse_data_cache_' cache_name '_rdm.mat']);
    if isfile(cache_file)
        c=matfile(cache_file); sz=size(c,'timecourse_RSA');
    else
        sz=[];
    end
    fprintf('%s: %d convolutional RDMs; max asym %.3g, diag %.3g, RDM-(1-RSM) %.3g, nonfinite %d; cache [%s]\n', ...
        models{m},numel(layer_names),max_asym,max_diag,max_rsm_error,nonfinite,num2str(sz));
end
