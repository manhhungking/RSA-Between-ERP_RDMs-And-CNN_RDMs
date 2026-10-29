function Identify_Removed_ICA_Components()
% Recover which original ICA components best explain each saved cleaned file.
% This uses the linear ICA back-projection and does not rerun ICLabel.
cfg = EEG_Preprocessing_Config();
subjects = [13 16 21 22 35 36];
repoDir = fileparts(fileparts(mfilename('fullpath')));
outDir = fullfile(repoDir, 'RSA_Outputs', 'Sensitivity_Rebuilt_ERP', ...
    'ResNet50-Places365_ICLabelEye0p80');
if ~isfolder(outDir), mkdir(outDir); end

participant = []; branch = strings(0,1); nRemoved = [];
components = strings(0,1); residualRMSE = [];
for s = subjects
    input = pop_loadset(fullfile(cfg.pre_ica_input_dir, sprintf('S%d_preprocessed.set',s)));
    paths = {
        fullfile(cfg.root_dir,'EEG_filt_artifact_from_filtOp1(2)_raw', ...
            sprintf('S%d_filtered_artifact.set',s)), ...
        fullfile(cfg.step1_dir,sprintf('S%d_ica_component_removed.set',s))};
    labels = ["legacy" "rebuilt"];
    for b = 1:2
        cleaned = pop_loadset(paths{b});
        n = size(input.icaweights,1) - size(cleaned.icaweights,1);
        [best,rmse] = recover_subset(input,cleaned,n);
        participant(end+1,1)=s; branch(end+1,1)=labels(b); %#ok<AGROW>
        nRemoved(end+1,1)=n; components(end+1,1)=string(mat2str(best)); %#ok<AGROW>
        residualRMSE(end+1,1)=rmse; %#ok<AGROW>
    end
end
T=table(participant,branch,nRemoved,components,residualRMSE);
writetable(T,fullfile(outDir,'ica_removed_component_provenance.csv'));
disp(T);
end

function [best,bestRmse] = recover_subset(input,cleaned,n)
ch=input.icachansind;
D=double(input.data(ch,:))-double(cleaned.data(ch,:));
if n==0
    best=[]; bestRmse=sqrt(mean(D(:).^2)); return
end
M=double(input.icaweights)*double(input.icasphere);
A=pinv(M); B=M*double(input.data(ch,:));
k=size(B,1); d2=sum(D(:).^2); total=numel(D);
dp=zeros(k,1); pnorm=zeros(k,1); cross=zeros(k,k);
for j=1:k
    dp(j)=A(:,j)'*(D*B(j,:)');
    pnorm(j)=sum(A(:,j).^2)*sum(B(j,:).^2);
end
for j=1:k
    for q=j+1:k
        cross(j,q)=(A(:,j)'*A(:,q))*(B(j,:)*B(q,:)');
        cross(q,j)=cross(j,q);
    end
end
if n==1
    candidates=(1:k)';
elseif n==2
    candidates=nchoosek(1:k,2);
else
    error('Subset recovery currently supports zero, one, or two removals.');
end
err=zeros(size(candidates,1),1);
for r=1:size(candidates,1)
    ix=candidates(r,:);
    ss=d2-2*sum(dp(ix))+sum(pnorm(ix));
    if numel(ix)==2, ss=ss+2*cross(ix(1),ix(2)); end
    err(r)=max(ss,0);
end
[v,r]=min(err); best=candidates(r,:); bestRmse=sqrt(v/total);
end
