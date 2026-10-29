% Independent, read-only RSA integrity checks. Run with:
%   run('RSA_scripts/Integrity_Audit/audit_rsa_integrity.m')
% No canonical cache, figure, or manuscript file is overwritten.
clear; clc;
repo = fileparts(fileparts(fileparts(mfilename('fullpath'))));
n300 = fileparts(fileparts(fileparts(repo)));
summer = fileparts(n300);
erp_dir = fullfile(n300, 'ERP_real_world(8)');
beh_dir = fullfile(n300, 'Behavioral', 'real');
category_dir = fullfile(summer, 'Stimulus', 'scenes', 'scenes_all_1');
cnn_root = fullfile(summer, 'Stimulus', 'scenes', 'placenet365-fine-tuned-RSA');
scene_dir = fullfile(cnn_root, 'scenes_all'); % actual notebook working directory
rdm_file = fullfile(cnn_root, 'RDM_files', 'ResNet50-Places365', 'conv1.mat');
rsm_file = fullfile(cnn_root, 'RSM_files', 'ResNet50-Places365', 'conv1.mat');
cache_file = fullfile(repo, 'RSA_Outputs', 'cache', ...
    'RSA_timecourse_data_cache_ResNet50_Places365_rdm.mat');
assert(isfile(rdm_file) && isfile(cache_file));
ss = load(rdm_file); names = fieldnames(ss); cnn = double(ss.(names{1}));
assert(isequal(size(cnn), [720 720]));
fprintf('CNN conv1: range %.6f..%.6f; symmetry max %.3g; diagonal max %.3g\n', ...
    min(cnn(:)), max(cnn(:)), max(abs(cnn-cnn'), [], 'all'), max(abs(diag(cnn))));
if isfile(rsm_file)
    rr = load(rsm_file); names = fieldnames(rr); rsm = double(rr.(names{1}));
    fprintf('CNN RDM versus 1-RSM max difference: %.3g\n', ...
        max(abs(cnn-(1-rsm)), [], 'all'));
end
cache = matfile(cache_file);
assert(isequal(size(cache, 'timecourse_RSA'), [34 49 4 175]));
times = double(cache.time_points);
[time_error, ti] = min(abs(times-100));
assert(time_error < 0.001);
categories=zeros(720,1);
category_names={'beach','city','forest','highway','mountain','office'};
for k=1:6
    for typ=1:2
        if typ==1, folder=[category_names{k} '_good'];
        else, folder=[category_names{k} '_bad']; end
        files=dir(fullfile(category_dir,folder,'*.jpg'));
        for q=1:numel(files)
            token=regexp(files(q).name,'^(\d+)([ab])\.jpg$','tokens','once');
            if isempty(token), continue; end
            if strcmp(token{2},'a'), off=0; else, off=360; end
            idx=str2double(token{1})+off;
            assert(idx>=1 && idx<=720 && categories(idx)==0);
            categories(idx)=k;
        end
    end
end
assert(all(categories>0),'Six-category image manifest incomplete');
labels = {'GA','BA','GD','BD'};
expected_scalp = {'MiPf','LLPf','RLPf','LMPf','RMPf','LDFr','RDFr', ...
    'LMFr','RMFr','LLFr','RLFr','LMCe','RMCe','LDCe','RDCe', ...
    'MiCe','MiPa','LLTe','RLTe','LDPa','RDPa','LLOc','RLOc', ...
    'LMOc','RMOc','MiOc'};
orig = nan(34,4); recalculated = nan(34,4); raw_rsa = nan(34,4);
counts = zeros(34,4); missing_csv = false(34,2); mapping_fail = false(34,4);
event_fail = false(34,4); pattern_zero = zeros(34,4); pattern_constant = zeros(34,4);
eeg_category_rsa=nan(34,4); cnn_category_rsa=nan(34,4);
eeg_between_minus_within=nan(34,4); cnn_between_minus_within=nan(34,4);
for participant = 6:39
    p = participant-5;
    erp_file = fullfile(erp_dir, sprintf('S%d.erp', participant));
    assert(isfile(erp_file), 'Missing ERP for S%d', participant);
    ee = load(erp_file, '-mat', 'ERP'); ERP = ee.ERP;
    assert(isequal(size(ERP.bindata), [30 175 1440]));
    assert(isequal({ERP.chanlocs(4:29).labels}, expected_scalp));
    [terr, e_ti] = min(abs(double(ERP.times)-100)); assert(terr<0.001);
    valid = find(squeeze(any(any(ERP.bindata ~= 0, 1), 2)))';
    all_patterns = double(squeeze(ERP.bindata(4:29,e_ti,valid)));
    normalized = zscore(all_patterns,0,2); % exact original operation
    observed_codes = double([ERP.EVENTLIST.eventinfo.code]);
    observed_bini = double([ERP.EVENTLIST.eventinfo.bini]);
    for c = 1:4
        lo = [1 721 361 1081]; hi = [360 1080 720 1440];
        offset = [0 360 360 720];
        which = find(valid>=lo(c) & valid<=hi(c));
        bins = valid(which); ids = bins-offset(c);
        counts(p,c) = numel(bins);
        if isempty(bins), mapping_fail(p,c)=true; continue; end
        event_fail(p,c) = any(~arrayfun(@(bin) ...
            any(observed_codes==bin & observed_bini==bin), bins));
        if c==1 || c==3, suffix='a'; image_num=ids;
        else, suffix='b'; image_num=ids-360; end
        for j=1:numel(ids)
            if ~isfile(fullfile(scene_dir, sprintf('%d%s.jpg', image_num(j), suffix)))
                mapping_fail(p,c)=true;
            end
        end
        csv_side = 1 + (c>=3);
        if c==2, csv_side=1; elseif c==3, csv_side=2; end
        if csv_side==1, csv_tag='att'; else, csv_tag='dst'; end
        csv_file = fullfile(beh_dir, sprintf('N300_scenes_%s_global_%d_2019.csv',csv_tag,participant));
        if isfile(csv_file)
            tab = readtable(csv_file,'TextType','string','VariableNamingRule','preserve');
            csv_images = string(tab.im);
            expected_paths = arrayfun(@(id) sprintf('%d%s.jpg',id,suffix), image_num, 'UniformOutput',false);
            for j=1:numel(expected_paths)
                exact_backslash = endsWith(csv_images, "\" + expected_paths{j}, 'IgnoreCase',true);
                exact_slash = endsWith(csv_images, "/" + expected_paths{j}, 'IgnoreCase',true);
                if ~any(exact_backslash | exact_slash)
                    mapping_fail(p,c)=true;
                end
            end
        else
            missing_csv(p,csv_side)=true;
        end
        pat = normalized(:,which); raw_pat=all_patterns(:,which);
        pattern_zero(p,c)=sum(all(raw_pat==0,1));
        pattern_constant(p,c)=sum(std(pat,0,1)==0);
        eeg = 1-corr(pat,'Type','Spearman');
        raw_eeg = 1-corr(raw_pat,'Type','Spearman');
        sub_cnn=cnn(ids,ids);
        tri=tril(true(numel(ids)),-1);
        v=eeg(tri); w=sub_cnn(tri); valid_pairs=isfinite(v)&isfinite(w);
        assert(nnz(valid_pairs)>100);
        category_distance=double(categories(ids)~=categories(ids)');
        category_vector=category_distance(tri);
        eeg_category_rsa(p,c)=corr(tiedrank(v(valid_pairs)),tiedrank(category_vector(valid_pairs)));
        cnn_category_rsa(p,c)=corr(tiedrank(w(valid_pairs)),tiedrank(category_vector(valid_pairs)));
        eeg_between_minus_within(p,c)=mean(v(category_vector==1),'omitnan')-mean(v(category_vector==0),'omitnan');
        cnn_between_minus_within(p,c)=mean(w(category_vector==1),'omitnan')-mean(w(category_vector==0),'omitnan');
        % Independent RSA: Pearson correlation of average-tie ranks.
        recalculated(p,c)=corr(tiedrank(v(valid_pairs)),tiedrank(w(valid_pairs)));
        rv=raw_eeg(tri); raw_good=isfinite(rv)&isfinite(w);
        raw_rsa(p,c)=corr(tiedrank(rv(raw_good)),tiedrank(w(raw_good)));
        orig(p,c)=cache.timecourse_RSA(p,1,c,ti);
        if (participant==6 || participant==19) && numel(ids)>2
            i=1; j=2;
            direct=1-corr(pat(:,i),pat(:,j),'Type','Spearman');
            fprintf('PAIR S%d %s: ERP bins %d/%d -> %d%s.jpg/%d%s.jpg -> CNN indices %d/%d; EEG direct %.9f, EEG matrix %.9f, CNN %.9f\n', ...
                participant,labels{c},bins(i),bins(j),image_num(i),suffix,image_num(j),suffix,ids(i),ids(j),direct,eeg(i,j),sub_cnn(i,j));
        end
        if participant==6 && c==1
            fprintf('S6 GA EEG RDM range %.6f..%.6f; CNN RDM range %.6f..%.6f; finite pairs %d/%d\n', ...
                min(v,[],'omitnan'),max(v,[],'omitnan'),min(w),max(w),nnz(valid_pairs),numel(v));
            self=corr(tiedrank(v(valid_pairs)),tiedrank(v(valid_pairs)));
            rng(42,'twister'); shuffled=zeros(100,1);
            for k=1:100
                perm=randperm(numel(ids)); wc=sub_cnn(perm,perm); ws=wc(tri);
                keep=isfinite(v)&isfinite(ws);
                shuffled(k)=corr(tiedrank(v(keep)),tiedrank(ws(keep)));
            end
            fprintf('CONTROLS self=%.9f shuffled mean=%.9f sd=%.9f range=%.9f..%.9f (seed 42, n=100)\n', ...
                self,mean(shuffled),std(shuffled),min(shuffled),max(shuffled));
            syn=(1:200)'; rng(7,'twister'); syn2=syn+0.1*randn(size(syn));
            fprintf('SYNTHETIC Spearman related=%.9f reversed=%.9f\n', ...
                corr(tiedrank(syn),tiedrank(syn2)),corr(tiedrank(syn),tiedrank(-syn)));
        end
    end
    fprintf('S%d counts GA/BA/GD/BD: %d/%d/%d/%d; RSA conv1 100 ms: %.6f %.6f %.6f %.6f\n', ...
        participant,counts(p,:),recalculated(p,:));
end
diffs=abs(orig-recalculated);
fprintf('ALL 34: cache-vs-recalculated maximum abs difference %.9g; median %.9g\n', ...
    max(diffs,[],'all','omitnan'),median(diffs(:),'omitnan'));
fprintf('Counts mean GA/BA/GD/BD %.3f %.3f %.3f %.3f; min %d %d %d %d\n', ...
    mean(counts,1),min(counts,[],1));
fprintf('Mapping failures %d, event-code failures %d, missing CSV participants %d, zero patterns %d, constant patterns %d\n', ...
    nnz(mapping_fail),nnz(event_fail),nnz(any(missing_csv,2)),sum(pattern_zero,'all'),sum(pattern_constant,'all'));
fprintf('Published pipeline mean conv1 100 ms GA/BA/GD/BD: %.9f %.9f %.9f %.9f\n',mean(orig,1,'omitnan'));
fprintf('No channel-wise zscore mean conv1 100 ms GA/BA/GD/BD: %.9f %.9f %.9f %.9f\n',mean(raw_rsa,1,'omitnan'));
fprintf('Mean paired change (raw minus pipeline): %.9f %.9f %.9f %.9f\n',mean(raw_rsa-orig,1,'omitnan'));
fprintf('EEG six-category RSA mean GA/BA/GD/BD: %.6f %.6f %.6f %.6f\n',mean(eeg_category_rsa,1,'omitnan'));
fprintf('CNN six-category RSA mean GA/BA/GD/BD: %.6f %.6f %.6f %.6f\n',mean(cnn_category_rsa,1,'omitnan'));
fprintf('EEG between-minus-within RDM mean GA/BA/GD/BD: %.6f %.6f %.6f %.6f\n',mean(eeg_between_minus_within,1,'omitnan'));
fprintf('CNN between-minus-within RDM mean GA/BA/GD/BD: %.6f %.6f %.6f %.6f\n',mean(cnn_between_minus_within,1,'omitnan'));
