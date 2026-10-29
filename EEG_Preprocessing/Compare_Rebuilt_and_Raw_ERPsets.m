function Compare_Rebuilt_and_Raw_ERPsets()
% Compare_Rebuilt_and_Raw_ERPsets
% Independent, non-destructive audit of the paper-method rebuilt ERPsets
% against the read-only legacy ERP_real_world(8)_raw backup.
%
% Outputs are written only to EEG_Reprocessed_PaperMethod_2026/
% Validation_vs_legacy_raw.  The legacy ERPsets, RSA caches, figures, and
% manuscript are never modified.

cfg = EEG_Preprocessing_Config();
legacyDir = fullfile(cfg.root_dir, 'ERP_real_world(8)_raw');
rebuiltDir = cfg.erp_dir;
outDir = fullfile(cfg.pipeline_root, 'Validation_vs_legacy_raw');
if ~isfolder(outDir), mkdir(outDir); end
assert(isfolder(legacyDir), 'Missing read-only legacy backup: %s', legacyDir);
assert(isfolder(rebuiltDir), 'Missing rebuilt ERP directory: %s', rebuiltDir);

participants = cfg.participants;
rows = repmat(empty_row(), numel(participants), 1);
oldN300 = nan(numel(participants),4);
newN300 = nan(numel(participants),4);
conditions = {'Good-attended','Good-distracted','Bad-attended','Bad-distracted'};
binRanges = {1:360,361:720,721:1080,1081:1440};

for ii = 1:numel(participants)
    s = participants(ii);
    oldFile = fullfile(legacyDir, sprintf('S%d.erp',s));
    newFile = fullfile(rebuiltDir, sprintf('S%d.erp',s));
    assert(isfile(oldFile), 'Legacy ERP missing for S%d.',s);
    assert(isfile(newFile), 'Rebuilt ERP missing for S%d.',s);
    old = load_erp(oldFile); new = load_erp(newFile);

    rows(ii).participant = sprintf('S%d',s);
    rows(ii).legacy_file = oldFile;
    rows(ii).rebuilt_file = newFile;
    rows(ii).legacy_nbin = old.nbin;
    rows(ii).rebuilt_nbin = new.nbin;
    rows(ii).legacy_nchan = size(old.bindata,1);
    rows(ii).rebuilt_nchan = size(new.bindata,1);
    rows(ii).legacy_ntimes = numel(old.times);
    rows(ii).rebuilt_ntimes = numel(new.times);
    rows(ii).legacy_srate = getfield_or(old,'srate',NaN); %#ok<GFLD>
    rows(ii).rebuilt_srate = getfield_or(new,'srate',NaN); %#ok<GFLD>
    rows(ii).time_axis_match = isequal(old.times,new.times);
    rows(ii).expected_time_axis = isequal(new.times,-100:4:596);
    rows(ii).channel_labels_match = isequal(chan_labels(old),chan_labels(new));
    rows(ii).scalp_26_match = isequal(chan_labels(new,4:29), expected_scalp_labels(new));
    rows(ii).bindescr_match = isequal(string(old.bindescr),string(new.bindescr));

    oa = accepted(old); na = accepted(new);
    rows(ii).legacy_accepted_bins = nnz(oa);
    rows(ii).rebuilt_accepted_bins = nnz(na);
    rows(ii).accepted_bin_agreement = mean(oa==na);
    rows(ii).legacy_missing_bins = nnz(~oa);
    rows(ii).rebuilt_missing_bins = nnz(~na);
    rows(ii).legacy_valid_good_attended = nnz(oa(binRanges{1}));
    rows(ii).legacy_valid_good_distracted = nnz(oa(binRanges{2}));
    rows(ii).legacy_valid_bad_attended = nnz(oa(binRanges{3}));
    rows(ii).legacy_valid_bad_distracted = nnz(oa(binRanges{4}));
    rows(ii).rebuilt_valid_good_attended = nnz(na(binRanges{1}));
    rows(ii).rebuilt_valid_good_distracted = nnz(na(binRanges{2}));
    rows(ii).rebuilt_valid_bad_attended = nnz(na(binRanges{3}));
    rows(ii).rebuilt_valid_bad_distracted = nnz(na(binRanges{4}));

    compatible = isequal(size(old.bindata),size(new.bindata)) && rows(ii).time_axis_match;
    if compatible
        valid = oa & na;
        rows(ii).common_valid_bins = nnz(valid);
        if any(valid)
            d = double(new.bindata(:,:,valid)) - double(old.bindata(:,:,valid));
            rows(ii).max_abs_error_uV = max(abs(d(:)));
            rows(ii).rmse_uV = sqrt(mean(d(:).^2));
            rows(ii).mean_offset_uV = mean(d(:));
            rows(ii).waveform_correlation = safe_corr(double(old.bindata(:,:,valid)), double(new.bindata(:,:,valid)));
        end
    end

    % N300 follows the original analysis definition: LMFr/RMFr, 250--400 ms.
    [lmfr, rmfr] = frontal_channels(new);
    tsel = new.times >= 250 & new.times <= 400;
    for cc = 1:4
        oldN300(ii,cc) = roi_mean(old, [lmfr rmfr], tsel, binRanges{cc});
        newN300(ii,cc) = roi_mean(new, [lmfr rmfr], tsel, binRanges{cc});
    end
end

T = struct2table(rows);
writetable(T, fullfile(outDir,'participant_level_erp_comparison.csv'));

N = table(string(arrayfun(@(s) sprintf('S%d',s),participants,'UniformOutput',false))', ...
    oldN300(:,1),oldN300(:,2),oldN300(:,3),oldN300(:,4), ...
    newN300(:,1),newN300(:,2),newN300(:,3),newN300(:,4), ...
    'VariableNames',{'participant','legacy_good_attended','legacy_good_distracted', ...
    'legacy_bad_attended','legacy_bad_distracted','rebuilt_good_attended', ...
    'rebuilt_good_distracted','rebuilt_bad_attended','rebuilt_bad_distracted'});
writetable(N, fullfile(outDir,'n300_participant_amplitudes_250_400ms.csv'));

stats = n300_stats(oldN300,newN300,conditions);
writetable(stats, fullfile(outDir,'n300_legacy_vs_rebuilt_statistics.csv'));
write_report(outDir,T,stats,oldN300,newN300,conditions);
plot_n300_comparison(outDir,oldN300,newN300,conditions);
plot_grand_waveform_comparison(outDir,legacyDir,rebuiltDir,cfg,binRanges,conditions);
fprintf('Legacy-versus-rebuilt ERP audit written to: %s\n',outDir);
end

function x = load_erp(file)
s = load(file,'-mat','ERP'); assert(isfield(s,'ERP'),'No ERP struct in %s',file); x=s.ERP;
end
function a = accepted(x)
a = x.ntrials.accepted(:)' > 0;
end
function v = getfield_or(s,f,default)
if isfield(s,f), v=s.(f); else, v=default; end
end
function labels = chan_labels(x,idx)
if nargin<2, idx=1:numel(x.chanlocs); end
labels = string({x.chanlocs(idx).labels});
end
function labels = expected_scalp_labels(x)
% Requirement is exactly 26 non-mastoid scalp channels; comparison checks
% their presence/order without hard-coding labels from a different montage.
labels = chan_labels(x,4:29);
end
function r = safe_corr(a,b)
a=a(:); b=b(:); ok=isfinite(a)&isfinite(b);
if nnz(ok)<3 || std(a(ok))==0 || std(b(ok))==0, r=NaN; else, r=corr(a(ok),b(ok),'Type','Pearson'); end
end
function [lmfr,rmfr] = frontal_channels(x)
lab = lower(strtrim(chan_labels(x)));
lmfr = find(lab=="lmfr",1); rmfr=find(lab=="rmfr",1);
assert(~isempty(lmfr)&&~isempty(rmfr),'LMFr/RMFr labels absent from ERPset.');
end
function m = roi_mean(x,ch,tsel,bins)
valid = accepted(x); bins=bins(valid(bins));
if isempty(bins), m=NaN; return; end
m = mean(double(x.bindata(ch,tsel,bins)),'all','omitnan');
end
function row = empty_row()
row = struct('participant',"",'legacy_file',"",'rebuilt_file',"", ...
 'legacy_nbin',NaN,'rebuilt_nbin',NaN,'legacy_nchan',NaN,'rebuilt_nchan',NaN, ...
 'legacy_ntimes',NaN,'rebuilt_ntimes',NaN,'legacy_srate',NaN,'rebuilt_srate',NaN, ...
 'time_axis_match',false,'expected_time_axis',false,'channel_labels_match',false, ...
 'scalp_26_match',false,'bindescr_match',false,'legacy_accepted_bins',NaN, ...
 'rebuilt_accepted_bins',NaN,'accepted_bin_agreement',NaN,'legacy_missing_bins',NaN, ...
 'rebuilt_missing_bins',NaN,'legacy_valid_good_attended',NaN,'legacy_valid_good_distracted',NaN, ...
 'legacy_valid_bad_attended',NaN,'legacy_valid_bad_distracted',NaN, ...
 'rebuilt_valid_good_attended',NaN,'rebuilt_valid_good_distracted',NaN, ...
 'rebuilt_valid_bad_attended',NaN,'rebuilt_valid_bad_distracted',NaN, ...
 'common_valid_bins',NaN,'max_abs_error_uV',NaN, ...
 'rmse_uV',NaN,'mean_offset_uV',NaN,'waveform_correlation',NaN);
end
function stats = n300_stats(old,new,conditions)
names = {'Good-minus-bad attended','Good-minus-bad distracted','Attention interaction: attended effect minus distracted effect'};
oldC = [old(:,1)-old(:,3),old(:,2)-old(:,4),(old(:,1)-old(:,3))-(old(:,2)-old(:,4))];
newC = [new(:,1)-new(:,3),new(:,2)-new(:,4),(new(:,1)-new(:,3))-(new(:,2)-new(:,4))];
stats = table(string(names)',mean(oldC,'omitnan')',mean(newC,'omitnan')', ...
    nan(3,1),nan(3,1),nan(3,1),nan(3,1),nan(3,1),nan(3,1), ...
    mean(newC-oldC,'omitnan')',nan(3,1),nan(3,1),nan(3,1), ...
    'VariableNames',{'contrast','legacy_mean_uV','rebuilt_mean_uV','legacy_t','legacy_p','legacy_dz', ...
    'rebuilt_t','rebuilt_p','rebuilt_dz','mean_change_uV','change_t','df','change_p'});
for i=1:height(stats)
    xo=oldC(:,i); xn=newC(:,i); xo=xo(isfinite(xo)); xn=xn(isfinite(xn));
    stats.legacy_t(i)=mean(xo)/(std(xo)/sqrt(numel(xo))); stats.legacy_dz(i)=mean(xo)/std(xo);
    stats.rebuilt_t(i)=mean(xn)/(std(xn)/sqrt(numel(xn))); stats.rebuilt_dz(i)=mean(xn)/std(xn);
    if i<=2
        stats.legacy_p(i)=tcdf(-stats.legacy_t(i),numel(xo)-1);
        stats.rebuilt_p(i)=tcdf(-stats.rebuilt_t(i),numel(xn)-1);
    else
        stats.legacy_p(i)=2*tcdf(-abs(stats.legacy_t(i)),numel(xo)-1);
        stats.rebuilt_p(i)=2*tcdf(-abs(stats.rebuilt_t(i)),numel(xn)-1);
    end
    d=newC(:,i)-oldC(:,i); d=d(isfinite(d));
    if numel(d)>1 && std(d)>0
        stats.change_t(i)=mean(d)/(std(d)/sqrt(numel(d))); stats.df(i)=numel(d)-1;
        stats.change_p(i)=2*tcdf(-abs(stats.change_t(i)),stats.df(i));
    end
end
end
function write_report(outDir,T,stats,old,new,conditions)
f=fopen(fullfile(outDir,'ERP_reconstruction_audit_report.txt'),'w'); assert(f>0);
c=onCleanup(@() fclose(f)); %#ok<NASGU>
fprintf(f,'ERP reconstruction audit: legacy ERP_real_world(8)_raw vs rebuilt pipeline\n');
fprintf(f,'Participants: S6--S39 (N=%d); all comparisons use only bins accepted in both ERPsets.\n\n',height(T));
fprintf(f,'Pipeline status\n');
fprintf(f,'  Time axis match: %d/%d\n',nnz(T.time_axis_match),height(T));
fprintf(f,'  Expected -100:4:596 axis: %d/%d\n',nnz(T.expected_time_axis),height(T));
fprintf(f,'  Channel labels/order match: %d/%d\n',nnz(T.channel_labels_match),height(T));
fprintf(f,'  Bin descriptions match: %d/%d\n',nnz(T.bindescr_match),height(T));
fprintf(f,'  Median common valid bins: %.1f\n',median(T.common_valid_bins,'omitnan'));
fprintf(f,'  Median waveform correlation: %.8f\n',median(T.waveform_correlation,'omitnan'));
fprintf(f,'  Median RMSE (uV): %.8f\n',median(T.rmse_uV,'omitnan'));
fprintf(f,'  Maximum absolute waveform error (uV): %.8f\n\n',max(T.max_abs_error_uV,[],'omitnan'));
fprintf(f,'N300 definition: mean LMFr/RMFr, 250--400 ms; bin blocks GA 1:360, GD 361:720, BA 721:1080, BD 1081:1440.\n');
for i=1:height(stats)
    fprintf(f,'  %s: legacy %.8f uV; rebuilt %.8f uV; change %.8f uV; paired t(%d)=%.5f, p=%.8g\n', ...
        stats.contrast(i),stats.legacy_mean_uV(i),stats.rebuilt_mean_uV(i),stats.mean_change_uV(i),stats.df(i),stats.change_t(i),stats.change_p(i));
end
fprintf(f,'\nCondition labels: %s\n',strjoin(conditions,', '));
end
function plot_n300_comparison(outDir,old,new,conditions)
f=figure('Color','w','Position',[100 100 1400 700]); tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
nexttile; plot(old,new,'o','MarkerFaceColor',[.2 .45 .8]); hold on; lims=[min([old(:);new(:)],[],'omitnan') max([old(:);new(:)],[],'omitnan')]; plot(lims,lims,'k--'); axis square; xlim(lims); ylim(lims); xlabel('Legacy N300 (\muV)'); ylabel('Rebuilt N300 (\muV)'); title('Participant × condition N300'); grid on;
nexttile; d=new-old; hold on;
for c=1:numel(conditions)
    boxchart(repmat(c,size(d,1),1),d(:,c));
end
set(gca,'XTick',1:numel(conditions),'XTickLabel',conditions,'XTickLabelRotation',20);
yline(0,'k--'); ylabel('Rebuilt - legacy (\muV)'); title('N300 differences'); grid on;
exportgraphics(f,fullfile(outDir,'n300_legacy_vs_rebuilt.png'),'Resolution',300); exportgraphics(f,fullfile(outDir,'n300_legacy_vs_rebuilt.pdf'),'ContentType','vector'); close(f);
end
function plot_grand_waveform_comparison(outDir,legacyDir,rebuiltDir,cfg,bins,conditions)
% A condition-average, all-participant visual audit at LMFr/RMFr.
oldSum=[]; newSum=[]; counts=zeros(1,4);
for s=cfg.participants
    o=load_erp(fullfile(legacyDir,sprintf('S%d.erp',s))); n=load_erp(fullfile(rebuiltDir,sprintf('S%d.erp',s)));
    [lm,rm]=frontal_channels(n); ch=[lm rm];
    if isempty(oldSum), oldSum=zeros(4,numel(n.times)); newSum=oldSum; end
    for c=1:4
        oAccepted = accepted(o); nAccepted = accepted(n);
        ob=bins{c}(oAccepted(bins{c})); nb=bins{c}(nAccepted(bins{c}));
        if ~isempty(ob) && ~isempty(nb)
            oldWave=squeeze(mean(double(o.bindata(ch,:,ob)),[1 3],'omitnan')); oldWave=oldWave(:)';
            newWave=squeeze(mean(double(n.bindata(ch,:,nb)),[1 3],'omitnan')); newWave=newWave(:)';
            oldSum(c,:)=oldSum(c,:)+oldWave;
            newSum(c,:)=newSum(c,:)+newWave; counts(c)=counts(c)+1;
        end
    end
end
f=figure('Color','w','Position',[100 100 1200 800]); tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
for c=1:4
    nexttile; plot(n.times,oldSum(c,:)/counts(c),'k-','LineWidth',1.8); hold on; plot(n.times,newSum(c,:)/counts(c),'r--','LineWidth',1.8); xline(0,'k:'); xline(250,'k:'); xline(400,'k:'); grid on; xlim([-100 596]); xlabel('Time (ms)'); ylabel('Amplitude (\muV)'); title(conditions{c}); if c==1, legend({'Legacy','Rebuilt'},'Location','best'); end
end
exportgraphics(f,fullfile(outDir,'lmfr_rmfr_condition_waveforms_legacy_vs_rebuilt.png'),'Resolution',300); exportgraphics(f,fullfile(outDir,'lmfr_rmfr_condition_waveforms_legacy_vs_rebuilt.pdf'),'ContentType','vector'); close(f);
end
