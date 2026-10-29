% Independent full-time-course RSA rebuild and no-zscore sensitivity analysis.
% Reads original S6-S39 ERPsets and current CNN RDM files. Never overwrites
% canonical caches or downstream statistics. Run from anywhere with run(...).
clear; clc;
tic;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
n300=fileparts(fileparts(fileparts(repo))); summer=fileparts(n300);
erp_dir=fullfile(n300,'ERP_real_world(8)');
cnn_root=fullfile(summer,'Stimulus','scenes','placenet365-fine-tuned-RSA','RDM_files');
out_dir=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
if ~isfolder(out_dir), mkdir(out_dir); end
models={'AlexNet-Places365','AlexNet-ImageNet', ...
    'ResNet18-Places365','ResNet18-ImageNet', ...
    'ResNet50-Places365','ResNet50-ImageNet'};
model_layers=[5 5 17 17 49 49];
participants=6:39;
conditions={'good_attended','bad_attended','good_distracted','bad_distracted'};
time_points=-100:4:596;
assert(numel(time_points)==175);
all_rdm=cell(1,sum(model_layers));
all_names=cell(1,sum(model_layers));
rdm_paths=cell(1,sum(model_layers));
model_indices=cell(1,6);
cursor=0;
for m=1:6
    folder=fullfile(cnn_root,models{m});
    if startsWith(models{m},'AlexNet')
        names={'features_0','features_3','features_6','features_8','features_10'};
    else
        files=dir(fullfile(folder,'*.mat'));
        names=erase({files.name},'.mat');
        names=names(~strcmp(names,'fc'));
    end
    assert(numel(names)==model_layers(m),'Layer inventory mismatch for %s',models{m});
    inds=cursor+(1:numel(names)); model_indices{m}=inds;
    for l=1:numel(names)
        path=fullfile(folder,[names{l} '.mat']);
        s=load(path); fields=fieldnames(s);
        assert(numel(fields)==1 && isequal(size(s.(fields{1})),[720 720]));
        rdm=double(s.(fields{1}));
        assert(all(isfinite(rdm),'all'));
        assert(max(abs(rdm-rdm'),[],'all')<1e-12);
        assert(max(abs(diag(rdm)))<1e-12);
        all_rdm{inds(l)}=rdm; all_names{inds(l)}=names{l};
        rdm_paths{inds(l)}=path;
    end
    cursor=cursor+numel(names);
end
assert(cursor==142);
alternate_file=fullfile(out_dir,'alexnet_imagenet_features_10_rebuilt.mat');
assert(isfile(alternate_file),'Run rebuild_alexnet_imagenet_final_rdm.py first');
s=load(alternate_file,'features_10_rebuilt'); alt_cnn=s.features_10_rebuilt;
assert(isequal(size(alt_cnn),[720 720]) && all(isfinite(alt_cnn),'all'));
clear s;
rho_z=nan(34,142,4,175); rho_raw=nan(34,142,4,175);
rho_alt_z=nan(34,4,175); rho_alt_raw=nan(34,4,175);
valid_counts=zeros(34,4); nonempty_counts=zeros(34,1);
expected_channels={'MiPf','LLPf','RLPf','LMPf','RMPf','LDFr','RDFr', ...
    'LMFr','RMFr','LLFr','RLFr','LMCe','RMCe','LDCe','RDCe', ...
    'MiCe','MiPa','LLTe','RLTe','LDPa','RDPa','LLOc','RLOc', ...
    'LMOc','RMOc','MiOc'};
ranges=[1 360;721 1080;361 720;1081 1440];
offsets=[0 360 360 720];
for p=1:34
    subject=participants(p);
    e=load(fullfile(erp_dir,sprintf('S%d.erp',subject)),'-mat','ERP');
    ERP=e.ERP;
    assert(isequal(size(ERP.bindata),[30 175 1440]));
    assert(isequal({ERP.chanlocs(4:29).labels},expected_channels));
    assert(max(abs(double(ERP.times(:)')-time_points))<1e-6);
    valid=find(squeeze(any(any(ERP.bindata~=0,1),2)))';
    nonempty_counts(p)=numel(valid);
    for c=1:4
        which=find(valid>=ranges(c,1) & valid<=ranges(c,2));
        ids=valid(which)-offsets(c); n=numel(ids);
        assert(n>=100 && numel(unique(ids))==n);
        valid_counts(p,c)=n;
        tri=tril(true(n),-1); n_pairs=nnz(tri);
        C=zeros(n_pairs,143);
        for layer=1:142
            sub=all_rdm{layer}(ids,ids); values=sub(tri);
            C(:,layer)=standardize_ranks(values);
        end
        sub=alt_cnn(ids,ids); C(:,143)=standardize_ranks(sub(tri));
        E_z=zeros(n_pairs,175); E_raw=zeros(n_pairs,175);
        for ti=1:175
            % Original zscore is per scalp channel across ALL nonempty ERP
            % bins of this participant AT THIS TIME, before condition split.
            all_patterns=double(squeeze(ERP.bindata(4:29,ti,valid)));
            assert(all(isfinite(all_patterns),'all'));
            normalized=zscore(all_patterns,0,2);
            assert(all(isfinite(normalized),'all'));
            E_z(:,ti)=ranked_eeg_rdm(normalized(:,which),tri);
            E_raw(:,ti)=ranked_eeg_rdm(all_patterns(:,which),tri);
            if p==1 && c==1 && ti==51
                direct=1-corr(normalized(:,which),'Type','Spearman');
                dv=direct(tri); quick=1-corr(all_patterns(:,which),'Type','Spearman');
                assert(max(abs(dv-(1-eeg_rank_similarity(normalized(:,which),tri))),[],'all')<1e-12);
                assert(all(isfinite(quick(tri))));
                target=all_rdm{1}(ids,ids); cv=target(tri);
                direct_rho=corr(dv,cv,'Type','Spearman');
                optimized_rho=(C(:,1)'*E_z(:,ti))/(n_pairs-1);
                fprintf('Preflight direct/optimized RSA: %.12f / %.12f; delta %.9g\n', ...
                    direct_rho,optimized_rho,optimized_rho-direct_rho);
                assert(abs(direct_rho-optimized_rho)<1e-12);
            end
        end
        Rz=(C'*E_z)/(n_pairs-1);
        Rraw=(C'*E_raw)/(n_pairs-1);
        assert(all(isfinite(Rz),'all') && all(isfinite(Rraw),'all'));
        rho_z(p,:,c,:)=reshape(Rz(1:142,:),[1 142 1 175]);
        rho_raw(p,:,c,:)=reshape(Rraw(1:142,:),[1 142 1 175]);
        rho_alt_z(p,c,:)=reshape(Rz(143,:),[1 1 175]);
        rho_alt_raw(p,c,:)=reshape(Rraw(143,:),[1 1 175]);
    end
    fprintf('Rebuilt S%d (%d/34), valid GA/BA/GD/BD = %d/%d/%d/%d; elapsed %.1f min\n', ...
        subject,p,valid_counts(p,:),toc/60);
end

summary_rows=cell(6,6);
for m=1:6
    inds=model_indices{m}; slug=lower(strrep(models{m},'-','_'));
    canonical=fullfile(repo,'RSA_Outputs','cache', ...
        ['RSA_timecourse_data_cache_' slug '_rdm.mat']);
    s=load(canonical,'timecourse_RSA','time_points');
    assert(isequal(size(s.timecourse_RSA),[34 model_layers(m) 4 175]));
    assert(isequal(double(s.time_points(:)'),time_points));
    old=double(s.timecourse_RSA);
    z=squeeze_model(rho_z,inds); raw=squeeze_model(rho_raw,inds);
    delta=z-old; norm_delta=raw-z;
    max_abs_by_layer_condition_time=squeeze(max(abs(delta),[],1));
    mean_delta_by_layer_condition_time=squeeze(mean(delta,1));
    mean_normalization_delta_by_layer_condition_time=squeeze(mean(norm_delta,1));
    max_abs=max(abs(delta),[],'all'); mean_abs=mean(abs(delta),'all');
    mean_norm=mean(norm_delta,'all'); mean_abs_norm=mean(abs(norm_delta),'all');
    summary_rows(m,:)={models{m},max_abs,mean_abs, ...
        nnz(abs(delta)>1e-10),mean_norm,mean_abs_norm};
    layer_names=all_names(inds); %#ok<NASGU>
    representation_type='CNN RDM = 1 - Spearman RSM'; %#ok<NASGU>
    normalization='zscore(26 x all nonempty stimulus bins, 0, 2) at each participant/time'; %#ok<NASGU>
    timecourse_RSA=z; %#ok<NASGU>
    save(fullfile(out_dir,['cache_rebuilt_zscore_' slug '.mat']), ...
        'timecourse_RSA','time_points','participants','conditions','layer_names', ...
        'representation_type','normalization','valid_counts','rdm_paths','-v7.3');
    normalization='none (raw ERP scalp patterns)'; %#ok<NASGU>
    timecourse_RSA=raw; %#ok<NASGU>
    save(fullfile(out_dir,['cache_rebuilt_raw_' slug '.mat']), ...
        'timecourse_RSA','time_points','participants','conditions','layer_names', ...
        'representation_type','normalization','valid_counts','rdm_paths','-v7.3');
    save(fullfile(out_dir,['comparison_' slug '.mat']), ...
        'delta','norm_delta','max_abs_by_layer_condition_time', ...
        'mean_delta_by_layer_condition_time', ...
        'mean_normalization_delta_by_layer_condition_time', ...
        'time_points','participants','conditions','layer_names','-v7.3');
    [L,K,T]=ndgrid(1:model_layers(m),1:4,1:175);
    per_cell=table(L(:),K(:),time_points(T(:))', ...
        max_abs_by_layer_condition_time(:),mean_delta_by_layer_condition_time(:), ...
        mean_normalization_delta_by_layer_condition_time(:), ...
        'VariableNames',{'layer','condition','time_ms','max_abs_cache_error', ...
        'mean_rebuild_minus_old','mean_raw_minus_zscore'});
    writetable(per_cell,fullfile(out_dir,['comparison_' slug '_by_layer_condition_time.csv']));
    fprintf('%s: cache max abs %.9g, mean abs %.9g; raw-z mean %.9g, mean abs %.9g\n', ...
        models{m},max_abs,mean_abs,mean_norm,mean_abs_norm);
end
summary=cell2table(summary_rows,'VariableNames', ...
    {'model','max_abs_cache_error','mean_abs_cache_error', ...
    'n_cells_cache_error_gt_1e_10','mean_raw_minus_zscore', ...
    'mean_abs_raw_minus_zscore'});
writetable(summary,fullfile(out_dir,'six_model_cache_and_normalization_summary.csv'));
save(fullfile(out_dir,'alexnet_imagenet_final_layer_alternate_rsa.mat'), ...
    'rho_alt_z','rho_alt_raw','time_points','participants','conditions','-v7.3');
fprintf('Full six-model rebuild complete in %.2f minutes.\n',toc/60);

function result=squeeze_model(x,indices)
    result=x(:,indices,:,:);
end

function rank_z=standardize_ranks(values)
    values=double(values(:));
    assert(all(isfinite(values)) && numel(unique(values))>1);
    ranks=tiedrank(values);
    rank_z=(ranks-mean(ranks))/std(ranks,0);
end

function similar=eeg_rank_similarity(patterns,tri)
    ranks=tiedrank(patterns);
    rank_z=zscore(ranks,0,1);
    similar_matrix=(rank_z'*rank_z)/(size(patterns,1)-1);
    similar=similar_matrix(tri);
end

function rank_z=ranked_eeg_rdm(patterns,tri)
    % Use MATLAB's exact corr path. A rank-matrix dot product changes some
    % last-bit ties in EEG distances and can shift final RSA by ~1e-6.
    dissimilarity=1-corr(patterns,'Type','Spearman');
    rank_z=standardize_ranks(dissimilarity(tri));
end
