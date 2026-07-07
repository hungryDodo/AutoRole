# PAMAP2 Data Access Audit - Phase 4.10 Layer 0

## Environment

| Variable | Value |
|----------|-------|
| AUTOROLE_DATA_ROOT | (not set) |
| Effective User | appuser (uid=1000) |

## PAMAP2 Data Path

```
/home/appuser/projects/swarm_research/datasets/PAMAP2/PAMAP2_Dataset/
```

## Directory Structure

```
PAMAP2/
├── PAMAP2_Dataset/
│   ├── Protocol/          (9 subject files)
│   ├── Optional/          (5 subject files)
│   ├── readme.pdf
│   ├── DataCollectionProtocol.pdf
│   ├── DescriptionOfActivities.pdf
│   ├── PerformedActivitiesSummary.pdf
│   └── subjectInformation.pdf
├── PAMAP2_Dataset.zip
└── pamap2+physical+activity+monitoring.zip
```

## Subject Files

### Protocol/ (9 subjects: 101-109)
| File | Size |
|------|------|
| subject101.dat | 136M |
| subject102.dat | 198M |
| subject103.dat | 113M |
| subject104.dat | 147M |
| subject105.dat | 166M |
| subject106.dat | 161M |
| subject107.dat | 140M |
| subject108.dat | 182M |
| subject109.dat | 3.8M |

### Optional/ (5 subjects: 101, 105-106, 108-109)
| File | Size |
|------|------|
| subject101.dat | 116M |
| subject105.dat | 70M |
| subject106.dat | 59M |
| subject108.dat | 82M |
| subject109.dat | 87M |

## Missing Subjects

| Subject | Protocol | Optional |
|---------|----------|----------|
| 101 | Yes | Yes |
| 102 | Yes | **No** |
| 103 | Yes | **No** |
| 104 | Yes | **No** |
| 105 | Yes | Yes |
| 106 | Yes | Yes |
| 107 | Yes | **No** |
| 108 | Yes | Yes |
| 109 | Yes | Yes |

**Missing from Optional:** subjects 102, 103, 104, 107

## File Permissions Status

| Check | Result |
|-------|--------|
| Filesystem | Read-only (cannot touch) |
| Directory mode | 775 (drwxrwxr-x) |
| File mode | 600 (-rw-------) |
| File owner | 1009:1009 |
| Current user | appuser:appuser (uid=1000) |
| User in group 1009 | **No** |
| Files readable by appuser | **No** |

## Permission Issue

The PAMAP2 `.dat` files are owned by `uid=1009 gid=1009` with mode `0600` (read/write only by owner). The current user `appuser` (uid=1000) is not in group 1009, and therefore **cannot read the subject data files**.

## Readability Test

```
$ head subject101.dat
head: cannot open 'subject101.dat' for reading: Permission denied
```

## Recommended `data_dir` Configuration

```yaml
# In config.yaml or equivalent
data_dir: /home/appuser/projects/swarm_research/datasets/PAMAP2/PAMAP2_Dataset
```

## Blockers

1. **Permission denied on PAMAP2 subject files** - Files owned by user 1009 with mode 0600; current appuser (uid=1000) cannot read them
2. **AUTOROLE_DATA_ROOT not set** - No environment variable configured
3. **Filesystem mounted read-only** - Write operations fail with "Read-only file system" at mount level

## Test Results

```
17 tests: 9 passed, 8 failed
- test_autole_role_data_root_not_required_for_these_tests: PASSED
- test_pamap2_directory_exists: PASSED
- test_pamap2_dataset_directory_exists: PASSED
- test_protocol_directory_exists: PASSED
- test_optional_directory_exists: PASSED
- test_protocol_subject_files_exist: PASSED
- test_optional_subject_files_exist: PASSED
- test_protocol_subject_files_readable: FAILED (permission denied)
- test_optional_subject_files_readable: FAILED (permission denied)
- test_pamap2_root_is_readonly: FAILED (mount-level readonly detected)
- test_dataset_directory_is_readonly: FAILED (mount-level readonly detected)
- test_protocol_directory_is_readonly: FAILED (mount-level readonly detected)
- test_optional_directory_is_readonly: FAILED (mount-level readonly detected)
- test_no_write_access_to_any_dat_file: PASSED
- test_subject_file_sizes_are_nonzero: PASSED
- test_can_read_first_line_of_each_protocol_file: FAILED (permission denied)
- test_can_read_first_line_of_each_optional_file: FAILED (permission denied)
```

Note: "mount-level readonly" failure indicates the filesystem correctly rejects writes at the mount boundary.
