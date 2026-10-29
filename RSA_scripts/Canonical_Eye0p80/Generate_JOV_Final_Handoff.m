function Generate_JOV_Final_Handoff()
% Generate the final, read-only JOV analysis handoff from frozen canonical data.
% The only new inference is an explicitly exploratory 250--400 ms ROI family
% for ResNet50-Places365 (four prespecified condition contrasts).

tic;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
n300=fileparts(fileparts(fileparts(repo))); summer=fileparts(n300);
canon=fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026');
baout=fullfile(repo,'RSA_Outputs','BA_Explanatory_Audit_Canonical_Eye0p80');
out=fullfile(repo,'RSA_Outputs','JOV_Final_Analysis_Handoff');
tabdir=fullfile(out,'Tables'); figdir=fullfile(out,'Figures');
if ~isfolder(tabdir),mkdir(tabdir);end
if ~isfolder(figdir),mkdir(figdir);end

cache=load(fullfile(canon,'cache','canonical_eye0p80_all142_rsa.mat'));
assert(isequal(size(cache.all_RSA),[34 142 4 175]));
assert(isequal(cache.participants,6:39));
times=double(cache.time_points(:)');
assert(isequal(times,-100:4:596));
conditions={'Good-attended','Bad-attended','Good-distracted','Bad-distracted'};
short={'GA','BA','GD','BD'};

%% 1. Presented and accepted stimulus allocation.
categoryNames={'Beach','City','Forest','Highway','Mountain','Office'};
categoryDir=fullfile(summer,'Stimulus','scenes','scenes_all_1');
categories=zeros(720,1);
for k=1:6
    for typ=1:2
        if typ==1,suffix='_good';else,suffix='_bad';end
        fs=dir(fullfile(categoryDir,[lower(categoryNames{k}) suffix],'*.jpg'));
        for j=1:numel(fs)
            tok=regexp(fs(j).name,'^(\d+)([ab])\.jpg$','tokens','once');
            if isempty(tok),continue;end
            id=str2double(tok{1})+360*strcmp(tok{2},'b'); categories(id)=k;
        end
    end
end
assert(all(categories>0),'Stimulus category manifest is incomplete.');

ranges=[1 360;721 1080;361 720;1081 1440]; offsets=[0 360 360 720];
erpDir=fullfile(n300,'EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026','06_ERP_real_world');
totalByParticipant=zeros(34,1440); acceptedByParticipant=zeros(34,1440);
participantRows={};
for pi=1:34
    sid=pi+5; q=load(fullfile(erpDir,sprintf('S%d.erp',sid)),'-mat','ERP'); E=q.ERP;
    assert(E.nbin>=1440 && numel(E.ntrials.accepted)>=1440);
    total=double(E.ntrials.accepted(:)+E.ntrials.rejected(:)+E.ntrials.invalid(:));
    acc=double(E.ntrials.accepted(:));
    totalByParticipant(pi,:)=total'; acceptedByParticipant(pi,:)=acc';
    idsByCondition=cell(1,4);
    for c=1:4
        bins=(ranges(c,1):ranges(c,2))'; ids=bins-offsets(c);
        isPresented=total(bins)>0; isAccepted=acc(bins)>0;
        idsByCondition{c}=ids(isPresented);
        cc=histcounts(categories(ids(isPresented)),.5:1:6.5);
        ac=histcounts(categories(ids(isAccepted)),.5:1:6.5);
        participantRows(end+1,:)=[{sid,conditions{c},nnz(isPresented),nnz(isAccepted), ...
            sum(acc(bins)),sum(E.ntrials.rejected(bins)),sum(E.ntrials.invalid(bins))}, ...
            num2cell(cc),num2cell(ac)]; %#ok<AGROW>
    end
    % Every identity in each representativeness pool must be allocated to
    % exactly one attention condition before artifact rejection.
    goodUnion=union(idsByCondition{1},idsByCondition{3});
    badUnion=union(idsByCondition{2},idsByCondition{4});
    assert(numel(goodUnion)<=360 && numel(badUnion)<=360);
    assert(isempty(intersect(idsByCondition{1},idsByCondition{3})));
    assert(isempty(intersect(idsByCondition{2},idsByCondition{4})));
end
participantAllocation=cell2table(participantRows,'VariableNames', ...
    {'Participant','Condition','PresentedStimuli','AcceptedStimuli','AcceptedTrials','RejectedTrials','InvalidTrials', ...
    'PresentedBeach','PresentedCity','PresentedForest','PresentedHighway','PresentedMountain','PresentedOffice', ...
    'AcceptedBeach','AcceptedCity','AcceptedForest','AcceptedHighway','AcceptedMountain','AcceptedOffice'});
writetable(participantAllocation,fullfile(tabdir,'stimulus_allocation_by_participant.csv'));

% Cross-participant exposure frequency per identity. Derive attention status
% from the actual presentation bins, separately for good and bad pools.
identityRows={};
for pool=1:2
    base=(pool-1)*360;
    for local=1:360
        id=base+local; cat=categories(id);
        if pool==1
            attBins=local; disBins=local+360; exemplar='Good';
        else
            attBins=local+720; disBins=local+1080; exemplar='Bad';
        end
        nAtt=nnz(totalByParticipant(:,attBins)>0); nDis=nnz(totalByParticipant(:,disBins)>0);
        aAtt=nnz(acceptedByParticipant(:,attBins)>0); aDis=nnz(acceptedByParticipant(:,disBins)>0);
        identityRows(end+1,:)={id,exemplar,local,categoryNames{cat},nAtt,nDis,nAtt-nDis,aAtt,aDis,aAtt-aDis}; %#ok<AGROW>
    end
end
identityAllocation=cell2table(identityRows,'VariableNames',{'ImageID','Exemplar','LocalIdentity','SceneCategory', ...
    'PresentedAttendedN','PresentedDistractedN','PresentedAttMinusDistracted','AcceptedAttendedN','AcceptedDistractedN','AcceptedAttMinusDistracted'});
writetable(identityAllocation,fullfile(tabdir,'stimulus_allocation_by_identity.csv'));

% Compact balance audit by exemplar and category.
balanceRows={};
for pool=1:2
    exemplar=string({'Good','Bad'}); exemplar=exemplar(pool);
    for cat=0:6
        mask=strcmp(identityAllocation.Exemplar,exemplar);
        if cat>0,mask=mask & strcmp(identityAllocation.SceneCategory,categoryNames{cat});label=categoryNames{cat};else,label='All';end
        d=identityAllocation.PresentedAttMinusDistracted(mask);
        ad=identityAllocation.AcceptedAttMinusDistracted(mask);
        balanceRows(end+1,:)={char(exemplar),label,nnz(mask),mean(d),std(d),min(d),max(d),mean(abs(d)),mean(ad),std(ad),mean(abs(ad))}; %#ok<AGROW>
    end
end
balance=cell2table(balanceRows,'VariableNames',{'Exemplar','SceneCategory','Images','MeanPresentedImbalance','SDPresentedImbalance', ...
    'MinPresentedImbalance','MaxPresentedImbalance','MeanAbsPresentedImbalance','MeanAcceptedImbalance','SDAcceptedImbalance','MeanAbsAcceptedImbalance'});
writetable(balance,fullfile(tabdir,'stimulus_counterbalancing_summary.csv'));

%% 2. Exploratory N300-aligned 250--400 ms ROI for ResNet50-Places365.
idx=cache.modelIndices{5}; X=cache.all_RSA(:,idx,:,:); tm400=times>=250&times<=400; tm350=times>=250&times<=350;
W={[.5 .5 -.5 -.5],[.5 -.5 .5 -.5],[1 -1 -1 1],[0 1 0 -1]};
contrastNames={'Attention','Representativeness','Interaction','BA-BD'};
rng(42,'twister'); flips=2*(rand(10000,34)>.5)-1;
roiRows={}; vals400=zeros(34,4); vals350=zeros(34,4);
for k=1:4
    C400=squeeze(mean(X(:,:,:,tm400),[2 4])); v400=C400*W{k}'; vals400(:,k)=v400;
    C350=squeeze(mean(X(:,:,:,tm350),[2 4])); v350=C350*W{k}'; vals350(:,k)=v350;
    [mu,sd,lo,hi,dz]=describe(v400); p=perm_p(v400,flips);
    [mu0,sd0,lo0,hi0,dz0]=describe(v350); %#ok<ASGLU>
    roiRows(end+1,:)={contrastNames{k},250,400,mu,sd,lo,hi,dz,p,NaN,false,mu0,lo0,hi0,dz0}; %#ok<AGROW>
end
q=by_adjust(cell2mat(roiRows(:,9)));
for k=1:4,roiRows{k,10}=q(k);roiRows{k,11}=q(k)<.05;end
exploratory=cell2table(roiRows,'VariableNames',{'Contrast','ROIStartMs','ROIEndMs','MeanContrast','ParticipantSD','CI95Low','CI95High', ...
    'CohenDz','PPermutation','Q_BY_WithinFour','Significant_BY','Canonical250_350Mean','Canonical250_350CI95Low','Canonical250_350CI95High','Canonical250_350CohenDz'});
writetable(exploratory,fullfile(tabdir,'exploratory_R50P_N300_250_400_ROI.csv'));

participantROI=array2table([(6:39)' vals350 vals400],'VariableNames',{'Participant','Attention250_350','Representativeness250_350', ...
    'Interaction250_350','BA_BD250_350','Attention250_400','Representativeness250_400','Interaction250_400','BA_BD250_400'});
writetable(participantROI,fullfile(tabdir,'exploratory_R50P_N300_participant_contrasts.csv'));

%% 3. Verified RQ-level source tables and figure inventory.
peak=readtable(fullfile(canon,'Tables','canonical_peak_coverage.csv'),'TextType','string');
fdr=readtable(fullfile(canon,'Tables','canonical_BY_FDR_cluster_summary.csv'),'TextType','string');
delta=readtable(fullfile(canon,'Tables','canonical_delta_RSA_ROI.csv'),'TextType','string');
roi=readtable(fullfile(canon,'Tables','canonical_condition_ROI_model_level.csv'),'TextType','string');
writetable(peak,fullfile(tabdir,'RQ1_architecture_pretraining_summary.csv'));
writetable(fdr,fullfile(tabdir,'RQ2_RQ4_BY_cluster_summary.csv'));
writetable(roi,fullfile(tabdir,'RQ3_condition_ROI_summary.csv'));
writetable(delta,fullfile(tabdir,'RQ1_pretraining_delta_summary.csv'));

% Primary model temporal/layer and method-overlap summaries.
primary=load(fullfile(canon,'Statistics','resnet50_places365_canonical_inference.mat'),'result');
clusterRows={}; overlapRows={}; extentRows={};
for c=1:4
    cr=primary.result.cluster_results{c}; cmask=logical(cr.significant_mask); bmask=squeeze(primary.result.significant_BY(:,c,:));
    unionMask=cmask|bmask;
    overlapRows(end+1,:)={conditions{c},nnz(bmask),nnz(cmask),nnz(bmask&cmask), ...
        nnz(bmask&cmask)/max(1,nnz(unionMask)),nnz(bmask&cmask)/max(1,nnz(bmask)),nnz(bmask&cmask)/max(1,nnz(cmask))}; %#ok<AGROW>
    [bl,bt]=find(bmask); [cl,ct]=find(cmask);
    extentRows(end+1,:)={conditions{c},min_or_nan(bl),max_or_nan(bl),time_or_nan(bt,times,@min),time_or_nan(bt,times,@max), ...
        min_or_nan(cl),max_or_nan(cl),time_or_nan(ct,times,@min),time_or_nan(ct,times,@max)}; %#ok<AGROW>
    for j=1:numel(cr.clusters)
        z=cr.clusters(j);
        if z.p<.05
            clusterRows(end+1,:)={conditions{c},z.layer,times(z.start),times(z.stop),z.size,z.mass,z.p}; %#ok<AGROW>
        end
    end
end
primaryClusters=cell2table(clusterRows,'VariableNames',{'Condition','CNNLayer','StartMs','EndMs','Samples','ClusterMass','PCorrected'});
methodOverlap=cell2table(overlapRows,'VariableNames',{'Condition','BYCells','ClusterCells','OverlapCells','Jaccard','FractionBYInCluster','FractionClusterInBY'});
primaryExtent=cell2table(extentRows,'VariableNames',{'Condition','BYFirstLayer','BYLastLayer','BYFirstTimeMs','BYLastTimeMs', ...
    'ClusterFirstLayer','ClusterLastLayer','ClusterFirstTimeMs','ClusterLastTimeMs'});
writetable(primaryClusters,fullfile(tabdir,'primary_R50P_significant_clusters.csv'));
writetable(methodOverlap,fullfile(tabdir,'primary_R50P_BY_cluster_overlap.csv'));
writetable(primaryExtent,fullfile(tabdir,'primary_R50P_temporal_layer_extent.csv'));

% Existing participant-specific geometry diagnostics, summarized without
% introducing a new inferential family.
G=readtable(fullfile(baout,'Tables','participant_specific_CNN_geometry.csv'),'TextType','string');
E=readtable(fullfile(baout,'Tables','early_EEG_category_structure.csv'),'TextType','string');
geometryRows={}; combos=unique(G(:,1:2));
for i=1:height(combos)
    take=G.Model==combos.Model(i)&G.Pretraining==combos.Pretraining(i);
    d=G.CNNCategoryRSA(take&G.Condition=='Bad-attended')-G.CNNCategoryRSA(take&G.Condition=='Bad-distracted');
    [mu,sd,lo,hi,dz]=describe(d);
    geometryRows(end+1,:)={char(combos.Model(i)),char(combos.Pretraining(i)),'CNN category RSA','BA-BD',mu,sd,lo,hi,dz,'Descriptive diagnostic; not multiplicity-corrected'}; %#ok<AGROW>
end
d=E.EEGCategoryRSA_Zscore(E.Condition=='Bad-attended')-E.EEGCategoryRSA_Zscore(E.Condition=='Bad-distracted');
[mu,sd,lo,hi,dz]=describe(d);
geometryRows(end+1,:)={'EEG','Canonical z-scored','EEG category RSA 80-200 ms','BA-BD',mu,sd,lo,hi,dz,'Descriptive diagnostic; not multiplicity-corrected'};
geometrySummary=cell2table(geometryRows,'VariableNames',{'Source','Pretraining','Metric','Contrast','MeanDifference','ParticipantSD','CI95Low','CI95High','CohenDz','InferenceStatus'});
writetable(geometrySummary,fullfile(tabdir,'BA_BD_geometry_diagnostics.csv'));

evidence={ ...
    'RQ1','Supported','Peak and cluster coverage differ descriptively across architectures/pretraining sources; these are not direct corrected between-model tests.'; ...
    'RQ1','Supported','The only BY-significant pretraining ROI contrast is ResNet18 BA, 80-200 ms, Places365 minus ImageNet.'; ...
    'RQ1','Unsupported','Places365 is globally superior to ImageNet across architectures or conditions.'; ...
    'RQ2','Supported','Positive correspondence is temporally and layer distributed, with corrected point-wise cells and temporal clusters concentrated in model/condition-specific regions.'; ...
    'RQ2','Unsupported','Different significant masks prove layer or condition differences without a direct contrast.'; ...
    'RQ3','Supported','No model-level attention, representativeness, interaction, or BA-BD contrast survives canonical BY correction in either established ROI.'; ...
    'RQ3','Supported','BA has lower descriptive early RSA and fewer cluster-forming cells, but comparable valid stimulus counts and no excess participant variability.'; ...
    'RQ3','Exploratory','The 250-400 ms ResNet50-Places365 sensitivity is an ERP-motivated robustness analysis and does not replace 250-350 ms.'; ...
    'RQ4','Supported','BY-FDR tests individual layer-condition-time cells; cluster permutation tests contiguous positive temporal effects with max-cluster-mass correction across layers within condition.'; ...
    'RQ4','Supported','The two procedures answer complementary questions and need not yield identical masks.'};
evidenceT=cell2table(evidence,'VariableNames',{'ResearchQuestion','Status','Claim'});
writetable(evidenceT,fullfile(tabdir,'RQ_supported_unsupported_claims.csv'));

inventory={ ...
    'Primary','ResNet50-Places365 temporal/layer RSA','RSA_Outputs/Canonical_Eye0p80_2026/Figures/resnet50_places365_time_resolved_RSA.pdf','Results: RQ2/RQ4'; ...
    'Primary','ERP-motivated ROI contrasts','RSA_Outputs/JOV_Final_Analysis_Handoff/Figures/R50P_N300_ROI_sensitivity.pdf','Results: RQ3'; ...
    'Primary','Architecture/pretraining summary','RSA_Outputs/JOV_Final_Analysis_Handoff/Figures/architecture_pretraining_summary.pdf','Results: RQ1'; ...
    'Supplement','Stimulus counterbalancing','RSA_Outputs/JOV_Final_Analysis_Handoff/Figures/stimulus_counterbalancing_audit.pdf','Appendix / limitations'; ...
    'Supplement','BA temporal profiles','RSA_Outputs/BA_Explanatory_Audit_Canonical_Eye0p80/Figures/BA_condition_temporal_profiles.pdf','Appendix: BA diagnostics'; ...
    'Supplement','BA mechanism components','RSA_Outputs/BA_Explanatory_Audit_Canonical_Eye0p80/Figures/BA_mechanism_components.pdf','Appendix: BA diagnostics'; ...
    'Supplement','ResNet18 delta RSA','RSA_Outputs/Canonical_Eye0p80_2026/Figures/resnet18_delta_RSA.pdf','Appendix or RQ1 follow-up'; ...
    'Supplement','ResNet50-Places365 pointwise BY t map','RSA_Outputs/Canonical_Eye0p80_2026/Figures/resnet50_places365_one_sample_t_BY_FDR.pdf','Appendix: RQ4'};
inventoryT=cell2table(inventory,'VariableNames',{'Priority','Figure','Path','RecommendedPlacement'});
writetable(inventoryT,fullfile(tabdir,'figure_inventory.csv'));

%% 4. Publication figures.
make_roi_figure(exploratory,figdir);
make_architecture_figure(peak,delta,figdir);
make_counterbalance_figure(identityAllocation,participantAllocation,figdir);
fprintf('JOV final handoff analyses complete in %.2f min: %s\n',toc/60,out);
end

function make_roi_figure(T,figdir)
f=figure('Color','w','Position',[80 80 1180 520]); hold on;
y=1:4; colors=[.20 .50 .75;.80 .25 .20];
for j=1:2
    if j==1,mu=T.Canonical250_350Mean;lo=T.Canonical250_350CI95Low;hi=T.Canonical250_350CI95High;off=-.12;
    else,mu=T.MeanContrast;lo=T.CI95Low;hi=T.CI95High;off=.12;end
    errorbar(mu,y+off,mu-lo,hi-mu,'horizontal','o','Color',colors(j,:),'MarkerFaceColor',colors(j,:), ...
        'LineWidth',1.8,'CapSize',8,'MarkerSize',7);
end
xline(0,'--k','LineWidth',1); set(gca,'YTick',y,'YTickLabel',T.Contrast,'YDir','reverse','FontSize',12,'LineWidth',1);
xlabel('Participant-level RSA contrast (Spearman''s \rho)','FontSize',13,'FontWeight','bold');
title('ResNet50-Places365 ERP-motivated ROI sensitivity','FontSize',15,'FontWeight','bold');
legend({'250-350 ms (canonical)','250-400 ms (exploratory)'},'Location','best','Box','off'); grid on; box on;
exportgraphics(f,fullfile(figdir,'R50P_N300_ROI_sensitivity.pdf'),'ContentType','vector');
exportgraphics(f,fullfile(figdir,'R50P_N300_ROI_sensitivity.png'),'Resolution',300); close(f);
end

function make_architecture_figure(P,D,figdir)
labels=strcat(P.Model,"-",P.Pretraining); x=1:height(P);
f=figure('Color','w','Position',[60 60 1450 760]); tl=tiledlayout(2,2,'Padding','compact','TileSpacing','compact');
nexttile;bar(x,P.PeakRSA,'FaceColor',[.20 .55 .78]);ylabel('Peak RSA (\rho)');title('Poststimulus peak');
nexttile;bar(x,P.ClusterCoverage,'FaceColor',[.30 .65 .45]);ylabel('Significant-cluster coverage');title('Cluster coverage');
nexttile;bar(x,P.BYSignificantCells,'FaceColor',[.65 .45 .75]);ylabel('BY-significant cells');title('Point-wise BY-FDR');
nexttile;bar(x,P.SignificantClusters,'FaceColor',[.88 .52 .22]);ylabel('Significant clusters');title('Max-cluster-mass results');
for ax=findall(tl,'Type','axes')',set(ax,'XTick',x,'XTickLabel',labels,'XTickLabelRotation',28,'FontSize',11,'LineWidth',1,'Box','on');end
title(tl,'Canonical architecture/pretraining summary (N=34)','FontSize',16,'FontWeight','bold');
assert(nnz(D.Significant_BY)==1);
exportgraphics(f,fullfile(figdir,'architecture_pretraining_summary.pdf'),'ContentType','vector');
exportgraphics(f,fullfile(figdir,'architecture_pretraining_summary.png'),'Resolution',300);close(f);
end

function make_counterbalance_figure(I,P,figdir)
f=figure('Color','w','Position',[70 70 1320 520]);tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
nexttile; hold on; good=strcmp(I.Exemplar,'Good');bad=strcmp(I.Exemplar,'Bad');
histogram(I.PresentedAttMinusDistracted(good),'BinMethod','integers','FaceColor',[.20 .55 .78],'FaceAlpha',.65);
histogram(I.PresentedAttMinusDistracted(bad),'BinMethod','integers','FaceColor',[.80 .30 .25],'FaceAlpha',.55);
xlabel('Across-participant attended - distracted presentations');ylabel('Images');title('Identity-level counterbalancing');legend({'Good','Bad'},'Box','off');grid on;
nexttile;cats={'Beach','City','Forest','Highway','Mountain','Office'};M=zeros(4,6);
conditionNames={'Good-attended','Bad-attended','Good-distracted','Bad-distracted'};
for c=1:4
    for k=1:6
        M(c,k)=mean(P{strcmp(P.Condition,conditionNames{c}),['Accepted' cats{k}]});
    end
end
bar(M');set(gca,'XTick',1:6,'XTickLabel',cats,'XTickLabelRotation',20);ylabel('Mean accepted stimuli per participant');
title('Accepted category composition');legend({'GA','BA','GD','BD'},'Box','off','Location','best');grid on;
for ax=findall(f,'Type','axes')',set(ax,'FontSize',11,'LineWidth',1,'Box','on');end
exportgraphics(f,fullfile(figdir,'stimulus_counterbalancing_audit.pdf'),'ContentType','vector');
exportgraphics(f,fullfile(figdir,'stimulus_counterbalancing_audit.png'),'Resolution',300);close(f);
end

function [mu,sd,lo,hi,dz]=describe(v)
v=v(:);mu=mean(v);sd=std(v);half=tinv(.975,numel(v)-1)*sd/sqrt(numel(v));lo=mu-half;hi=mu+half;dz=mu/sd;
end
function p=perm_p(v,f),mu=mean(v);p=(nnz(abs(f*v/numel(v))>=abs(mu))+1)/(size(f,1)+1);end
function q=by_adjust(p),p=p(:);m=numel(p);[s,o]=sort(p);a=s.*m.*sum(1./(1:m))./(1:m)';a=flipud(cummin(flipud(a)));q=zeros(m,1);q(o)=min(a,1);end
function x=min_or_nan(v),if isempty(v),x=NaN;else,x=min(v);end,end
function x=max_or_nan(v),if isempty(v),x=NaN;else,x=max(v);end,end
function x=time_or_nan(idx,times,fun),if isempty(idx),x=NaN;else,x=fun(times(idx));end,end
