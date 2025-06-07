set.seed(77) # probably shouldn't matter for SVM but just in case
library('tictoc') # just to test timing
tic("loading dataset")

library('sqldf')
# f <- file("C://Users//tempadmin//Documents//MATLAB//DATA//N300//all_trials_global_ICA.csv")
f <- file("D://Oulun//Summer Internship//N300 1//Individual_ERP_Realworld(10)//all_trials_global.csv")
df <- sqldf("select * from f", dbname = tempfile(), file.format = list(header = T, row.names = F, sep=",")) # much faster SQL csv loader
# df <- read.csv("C://Users//tempadmin//Documents//MATLAB//DATA//N300//all_trials.csv", sep=",") # traditional csv loader

toc()

## data cleaning, adding variables to measure main effects
# df <- subset(df, df$category == 'GA' | df$category == 'BA' | df$category == 'GD' | df$category == 'BD')
df$category <- as.factor(df$category_labels)
df$attention <- as.factor(ifelse(grepl('A',df$category), 'attended', 'distracted'))
df$exemplar <- as.factor(ifelse(startsWith(as.character(df$category),'G'), 'good', 'bad'))

drops <- c("M1","M2","M3","M30")
df <- df[ , !(names(df) %in% drops)]

tic("performing PCA")
## PCA
PCA <- prcomp(df[startsWith(names(df),"M")], scale = TRUE, rank. = 7)
df_pc <- data.frame(PCA$x)
df_pc$PID <- df$PID
df_pc$timepoint <- df$timepoint
df_pc$category <- df$category
df_pc$attention <- df$attention
df_pc$exemplar <- df$exemplar
toc()


## pre-writing formulas to be used in SVM
x <- paste(names(df_pc[startsWith(names(df_pc),"PC")]), collapse = " + ")
# att_fml <- as.formula(paste('attention ~ ', x))
exp_fml <- as.formula(paste('exemplar ~ ', x))

rm(df)
rm(PCA)
df <- df_pc
rm(df_pc)

##### Doing it using doParallel #####

library('foreach')
library('doParallel')

# df <- subset(df_pc, df_pc$attention=="distracted")

tic("performed parallel SVM")

n_cores <- detectCores()
cluster <- makeCluster(n_cores - 2) # needs to be changed to not use all of CSC cores on one job? XD
registerDoParallel(cluster)

result <- 
  foreach(tp = unique(df$timepoint), .combine = rbind, .inorder = F) %:%      # for each timepoint
    foreach(sub = unique(df$PID), .combine = rbind, .inorder = F) %dopar% {   # for each subject
    
      train <- df[df$PID!=sub & df$timepoint==tp & df$attention=="attended",] # leave one out procedure: use every other subject as training data
      test <- df[df$PID==sub & df$timepoint==tp & df$attention=="attended",] # test on the subject who was left out
      
      classifier <- e1071::svm(formula = exp_fml, # train the classifier
                       data = train, 
                       type = 'C-classification', 
                       kernel = 'linear',
                       probability = F)
      
      y_pred <- predict(classifier, newdata = test) #, decision.values = TRUE, probability = TRUE)   # make predictions on the left out data
      
      res_att <- data.frame(attended = test$exemplar, attpred = y_pred) #, atprob = attributes(y_pred)$probabilities[, 2])   # convenient dataframe for temporarily storing attention results
      
      train <- df[df$PID!=sub & df$timepoint==tp & df$attention=="distracted",] # leave one out procedure: use every other subject as training data
      test <- df[df$PID==sub & df$timepoint==tp & df$attention=="distracted",] # test on the subject who was left out
      
      classifier <- e1071::svm(formula = exp_fml, # now train for distracted
                               data = train, 
                               type = 'C-classification', 
                               kernel = 'linear',
                               probability = F)
      
      y_pred <- predict(classifier, newdata = test) #, decision.values = TRUE, probability = TRUE) # test accuracy
      
      res_dst <- data.frame(distracted = test$exemplar, dstpred = y_pred) #, exprob = attributes(y_pred)$probabilities[, 2], Timepoint=tp, TestSub=sub)    # store exemplar results
      
      # roc <- pROC::roc(as.factor(res_att$attention), res_att$atprob)
      CM <- t(caret::confusionMatrix(res_att$attended, res_att$attpred)$overall) # compute attention accuracy
      
      att_res <- cbind(CM, Effect="attended", Timepoint=tp, TestSub=sub) # store results
      
      # roc <- pROC::roc(as.factor(res_exp$exemplar), res_exp$exprob)
      CM <- t(caret::confusionMatrix(res_dst$distracted, res_dst$dstpred)$overall) # compute exemplar accuracy
      
      dst_res <- cbind(CM, Effect="distracted", Timepoint=tp, TestSub=sub) # store results
      
      
      rbind(att_res,dst_res) # combine exemplar and attention results and iterate in parallel through all possible sub and timepoint combinations until final dataframe of all results is complete
    }

stopCluster(cluster)

toc()

result_df <- as.data.frame(result)

tic("saving dataset")

write.csv(result_df, "D:\\Oulun\\Summer Internship\\N300 1\\Individual_ERP_Realworld(10)\\PCA_SVM_GvB.csv") # write results to csv

toc()

result_df <- read.csv("D:\\Oulun\\Summer Internship\\N300 1\\Individual_ERP_Realworld(10)\\PCA_SVM_GvB.csv")
result_df <- result_df[,2:11]

result_df$Effect <- as.factor(result_df$Effect)
result_df$Timepoint <- as.integer(result_df$Timepoint)
result_df$TestSub <- as.factor(result_df$TestSub)

library('dplyr')
library('foreach')
library('doParallel')

accs_all <- result_df %>%
  mutate(across(where(function(x) !is.factor(x)), as.numeric))

#accs <- subset(accs_all, accs_all$Effect == "attended") # pick which factor you want to analyze
accs <- subset(accs_all, accs_all$Effect == "distracted")

crit_T <- qt(.95, length(unique(accs$TestSub))-1) # find the critical t value for significance

svm_mean <- NA
t_val <- NA
p_val <- NA
l_CI <- NA
u_CI <- NA
timepoint <- NA
isclust <- NA
# p_crit <- 1-(.05/length(unique(accs$Timepoint))) # bonferonni adjustment
chance <- 0.5 # probability of correct decoding at random
p_crit <- .05 # unadjusted alpha
# null_line <- rep(0.25, 34)


# make data frame of uncorrected t-test values
j <- 1
for (i in unique(accs$Timepoint)){
  svm_mean[j] <- mean(accs$Accuracy[accs$Timepoint==i]) # actual accuracy
  t_val[j] <- t.test(accs$Accuracy[accs$Timepoint==i]-chance, alternative = "greater", conf.level = p_crit)$statistic
  p_val[j] <- t.test(accs$Accuracy[accs$Timepoint==i]-chance, alternative = "greater", conf.level = p_crit)$p.value
  l_CI[j] <- t.test(accs$Accuracy[accs$Timepoint==i]-chance, alternative = "greater", conf.level = p_crit)$conf.int[1]
  u_CI[j] <- t.test(accs$Accuracy[accs$Timepoint==i]-chance, alternative = "less", conf.level = p_crit)$conf.int[2]
  isclust[j] <- ifelse(t_val[j] > crit_T, 1, 0)
  timepoint[j] <- i
  j = j+1
}

df_stats <- data.frame(timepoint,svm_mean,t_val,p_val,l_CI,u_CI,isclust)
sig <- ifelse(p_val<1-p_crit,"red","blue")
svm_diff <- svm_mean-chance

# plot uncorrected data
library('ggplot2')
ggplot(df_stats, aes(x = timepoint, y = svm_diff)) +
  geom_line(col=sig) +
  geom_ribbon(aes(ymin = l_CI, ymax = u_CI), alpha = 0.1)


# function to extract the largest cluster from a sequence
find_big_cluster <- function(vec, threshold) { 
  
  # Identify which values exceed the threshold
  exceeds <- vec > threshold
  
  # Use rle() to find run lengths of TRUE values
  rle_result <- rle(exceeds)
  
  # Extract lengths of clusters where the condition is met
  consecutive_counts <- rle_result$lengths[rle_result$values]
  
  max(consecutive_counts)
  
  # Return only non-zero counts
  #consecutive_counts[consecutive_counts > 0]
}

n_cores <- detectCores()
cluster <- makeCluster(n_cores - 2)
registerDoParallel(cluster)

n_sims <- 10000

# simulate null distribution using sign flipping 
clust_null <- 
  foreach(i = 1:n_sims, .combine = c, .inorder = F) %dopar% { # for every desired simulation
    flip <- sample(0:1,nrow(df_stats), replace = T) # make a random vector of 0s and 1s same length as df
    random_sample <- ifelse(flip == 1, df_stats$t_val*-1, df_stats$t_val) # conditionally flip sign based on random vector
    find_big_cluster(random_sample, threshold = crit_T) # return the largest cluster found in null distribution i
  }
stopCluster(cluster)

# function to mark clusters greater than .95 of the null distribution mass
mark_sig_cluster <- function(df, column, threshold, min_count) {
  values <- df[[column]]  # Extract column as a vector
  exceeds <- values > threshold  # Identify values that exceed the threshold
  
  rle_result <- rle(exceeds)  # Run-length encoding to find consecutive sequences
  run_lengths <- rle_result$lengths
  run_values <- rle_result$values
  
  # Identify start indices of each run
  start_indices <- cumsum(c(1, head(run_lengths, -1)))
  
  # Create an index vector covering all positions of valid runs
  valid_runs <- run_values & run_lengths >= min_count
  run_positions <- unlist(Map(seq, start_indices[valid_runs], start_indices[valid_runs] + run_lengths[valid_runs] - 1))
  
  # Initialize marking vector with 0s and set valid positions to 1
  marking_vector <- integer(length(values))
  marking_vector[run_positions] <- 1
  
  # Add the new column to the dataframe
  df$sig_cluster <- marking_vector
  return(df)
}

min_cluster <- quantile(clust_null, .95)

df_marked <- mark_sig_cluster(df_stats, "t_val", crit_T, min_cluster)

sig <- ifelse(df_marked$sig_cluster==1,"red","blue")

# plot perm cluster results
library('ggplot2')
ggplot(df_marked, aes(x = timepoint, y = svm_diff)) +
  geom_line(col=sig) +
  geom_ribbon(aes(ymin = l_CI, ymax = u_CI), alpha = 0.1) +
  scale_x_continuous(breaks = seq(min(df_marked$timepoint), max(df_marked$timepoint), by = 100)) +
  labs(x = "Timepoint (ms)", y = "SVM Classification Accuracy (%)") +
  # labs(title = "Permutation Plot on SVM Result on Distracted Factor") +
  # labs(title = "Permutation Plot on SVM Result on Attended Factor") +
  # theme(plot.title = element_text(hjust = 0.5))
  theme(
    axis.title = element_text(size = 20),  # axis title size
    axis.text = element_text(size = 18)    # axis tick label size
  )

observed_cluster <- find_big_cluster(df_marked$t_val, crit_T)
p_value <- sum(clust_null >= observed_cluster) / length(clust_null)
